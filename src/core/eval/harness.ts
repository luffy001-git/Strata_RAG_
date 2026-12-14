import type {
  Document,
  EvalDataset,
  EvalResult,
  EvalRun,
  StrategyConfig,
} from '../../domain/schemas';
import { routeJudgeGroundedAnswer } from '../../infrastructure/llm/routerService';
import type { IRagRepository } from '../../infrastructure/db/repository';
import { generateId } from '../ingestion/hash';
import { reindexDocumentPipeline } from '../ingestion/pipeline';
import { executeRagQuery } from '../rag/engine';
import {
  computeEmptySummary,
  computeRetrievalHitAndMrr,
  findDocumentsNeedingReindex,
  summarizeEvalResults,
} from './metrics';

export interface RunEvaluationParams {
  runName: string;
  dataset: EvalDataset;
  documentIds: string[];
  strategy: StrategyConfig;
  repository: IRagRepository;
  onRunInitialized: (run: EvalRun) => void;
  onCaseResult: (result: EvalResult, updatedRun: EvalRun) => void;
  onStatusMessage?: (message: string | null) => void;
  onCorpusReindexed?: () => Promise<void>;
  signal?: AbortSignal;
}

export async function runEvaluationSuite(
  params: RunEvaluationParams
): Promise<{ run: EvalRun; results: EvalResult[] }> {
  const {
    runName,
    dataset,
    documentIds,
    strategy,
    repository,
    onRunInitialized,
    onCaseResult,
    onStatusMessage,
    onCorpusReindexed,
    signal,
  } = params;

  const runId = generateId('eval');
  const startedAt = new Date().toISOString();

  let currentRun: EvalRun = {
    id: runId,
    name: runName,
    datasetId: dataset.id,
    datasetName: dataset.name,
    documentIds,
    strategy,
    status: 'running',
    summary: computeEmptySummary(dataset.cases.length),
    startedAt,
    completedAt: null,
  };

  await repository.saveEvalRun(currentRun);
  onRunInitialized(currentRun);

  // Ensure target documents are genuinely indexed under this run's chunking strategy/size/overlap
  const loadedDocs = (
    await Promise.all(documentIds.map((id) => repository.getDocumentById(id)))
  ).filter((d): d is Document => d !== null);

  const docsToReindex = findDocumentsNeedingReindex(loadedDocs, strategy, {
    matchSizeAndOverlap: true,
  }) as Document[];

  if (docsToReindex.length > 0) {
    for (let i = 0; i < docsToReindex.length; i++) {
      const doc = docsToReindex[i];
      if (signal?.aborted) {
        currentRun = {
          ...currentRun,
          status: 'stopped',
          completedAt: new Date().toISOString(),
        };
        await repository.saveEvalRun(currentRun);
        onStatusMessage?.(null);
        return { run: currentRun, results: [] };
      }

      onStatusMessage?.(
        `Syncing chunk index (${i + 1}/${docsToReindex.length}): re-indexing "${doc.title}" as ${strategy.chunkingStrategy} (${strategy.chunkSize}/${strategy.chunkOverlap})…`
      );

      await reindexDocumentPipeline({
        document: doc,
        repository,
        chunkingStrategy: strategy.chunkingStrategy,
        chunkSize: strategy.chunkSize,
        chunkOverlap: strategy.chunkOverlap,
        onProgress: (ev) => {
          onStatusMessage?.(
            `Syncing "${doc.title}" (${strategy.chunkingStrategy} ${strategy.chunkSize}/${strategy.chunkOverlap}): ${ev.message}`
          );
        },
        signal,
      });
    }
    await onCorpusReindexed?.();
  }

  onStatusMessage?.(`Running ${dataset.cases.length} benchmark cases under ${strategy.label}…`);

  const collectedResults: EvalResult[] = [];

  for (const evalCase of dataset.cases) {
    if (signal?.aborted) {
      currentRun = {
        ...currentRun,
        status: 'stopped',
        summary: summarizeEvalResults(collectedResults, dataset.cases.length),
        completedAt: new Date().toISOString(),
      };
      await repository.saveEvalRun(currentRun);
      onStatusMessage?.(null);
      return { run: currentRun, results: collectedResults };
    }

    try {
      const trace = await executeRagQuery({
        query: evalCase.question,
        documentIds,
        strategy,
        repository,
        persistTrace: false,
        signal,
      });

      const { hitAtK, reciprocalRank } = computeRetrievalHitAndMrr(trace.retrievedChunks, evalCase);
      const abstentionCorrect = evalCase.is_unanswerable ? trace.abstained : !trace.abstained;

      let groundednessScore = 0;
      let citationAccuracyScore = 0;
      let hasHallucinatedCitation = false;
      let judgeRationale = '';

      if (trace.abstained) {
        if (evalCase.is_unanswerable) {
          groundednessScore = 1;
          citationAccuracyScore = 1;
          hasHallucinatedCitation = false;
          judgeRationale = 'Correctly abstained on unanswerable question without hallucinating.';
        } else {
          groundednessScore = 0;
          citationAccuracyScore = 0;
          hasHallucinatedCitation = false;
          judgeRationale = `False abstention: ${trace.abstentionReason ?? 'Confidence below threshold.'}`;
        }
      } else {
        const verdict = await routeJudgeGroundedAnswer(
          {
            question: evalCase.question,
            expectedAnswer: evalCase.expected_answer,
            actualAnswer: trace.answer,
            isUnanswerable: evalCase.is_unanswerable,
            abstained: trace.abstained,
            chunks: trace.retrievedChunks.map((c) => ({
              citationIndex: c.citationIndex,
              pageNumber: c.pageNumber,
              content: c.content,
            })),
          },
          signal
        );

        groundednessScore = verdict.groundednessScore;
        citationAccuracyScore = verdict.citationAccuracyScore;
        hasHallucinatedCitation = verdict.hasHallucinatedCitation;
        judgeRationale = verdict.rationale;
      }

      const result: EvalResult = {
        id: generateId('res'),
        runId,
        caseId: evalCase.id,
        question: evalCase.question,
        expectedAnswer: evalCase.expected_answer,
        groundTruthSnippet: evalCase.ground_truth_snippet,
        expectedPage: evalCase.expected_page ?? null,
        isUnanswerable: evalCase.is_unanswerable,
        actualAnswer: trace.answer,
        abstained: trace.abstained,
        hitAtK,
        reciprocalRank,
        groundednessScore: Number(groundednessScore.toFixed(3)),
        citationAccuracyScore: Number(citationAccuracyScore.toFixed(3)),
        hasHallucinatedCitation,
        abstentionCorrect,
        judgeRationale,
        topScore: trace.topConfidenceScore,
        latencyMs: trace.latencies.totalMs,
        totalTokens: trace.usage.totalTokens,
        estimatedCostUsd: trace.usage.estimatedCostUsd,
        retrievedChunkIds: trace.retrievedChunks.map((c) => c.chunkId),
        retrievedPages: trace.retrievedChunks.map((c) => c.pageNumber),
        error: null,
      };

      collectedResults.push(result);
      await repository.saveEvalResult(result);

      currentRun = {
        ...currentRun,
        summary: summarizeEvalResults(collectedResults, dataset.cases.length),
      };
      await repository.saveEvalRun(currentRun);
      onCaseResult(result, currentRun);
    } catch (err) {
      if (err instanceof DOMException && err.name === 'AbortError') {
        currentRun = {
          ...currentRun,
          status: 'stopped',
          summary: summarizeEvalResults(collectedResults, dataset.cases.length),
          completedAt: new Date().toISOString(),
        };
        await repository.saveEvalRun(currentRun);
        onStatusMessage?.(null);
        return { run: currentRun, results: collectedResults };
      }

      const message = err instanceof Error ? err.message : 'Evaluation case failed';
      const failedResult: EvalResult = {
        id: generateId('res'),
        runId,
        caseId: evalCase.id,
        question: evalCase.question,
        expectedAnswer: evalCase.expected_answer,
        groundTruthSnippet: evalCase.ground_truth_snippet,
        expectedPage: evalCase.expected_page ?? null,
        isUnanswerable: evalCase.is_unanswerable,
        actualAnswer: '',
        abstained: false,
        hitAtK: false,
        reciprocalRank: 0,
        groundednessScore: 0,
        citationAccuracyScore: 0,
        hasHallucinatedCitation: false,
        abstentionCorrect: false,
        judgeRationale: `Execution error: ${message}`,
        topScore: 0,
        latencyMs: 0,
        totalTokens: 0,
        estimatedCostUsd: 0,
        retrievedChunkIds: [],
        retrievedPages: [],
        error: message,
      };

      collectedResults.push(failedResult);
      await repository.saveEvalResult(failedResult);

      currentRun = {
        ...currentRun,
        summary: summarizeEvalResults(collectedResults, dataset.cases.length),
      };
      await repository.saveEvalRun(currentRun);
      onCaseResult(failedResult, currentRun);
    }
  }

  currentRun = {
    ...currentRun,
    status: 'completed',
    summary: summarizeEvalResults(collectedResults, dataset.cases.length),
    completedAt: new Date().toISOString(),
  };
  await repository.saveEvalRun(currentRun);
  onStatusMessage?.(null);

  return { run: currentRun, results: collectedResults };
}

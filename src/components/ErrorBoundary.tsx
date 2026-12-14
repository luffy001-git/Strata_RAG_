import React from 'react';
import { AlertTriangle, RotateCcw } from 'lucide-react';

interface ErrorBoundaryState {
  hasError: boolean;
  error: Error | null;
}

export class ErrorBoundary extends React.Component<
  { children: React.ReactNode },
  ErrorBoundaryState
> {
  constructor(props: { children: React.ReactNode }) {
    super(props);
    this.state = { hasError: false, error: null };
  }

  static getDerivedStateFromError(error: Error): ErrorBoundaryState {
    return { hasError: true, error };
  }

  componentDidCatch(error: Error, info: React.ErrorInfo): void {
    console.error('[ErrorBoundary] Uncaught UI error:', error, info.componentStack);
  }

  private handleReset = (): void => {
    this.setState({ hasError: false, error: null });
  };

  render(): React.ReactNode {
    if (!this.state.hasError) {
      return this.props.children;
    }

    return (
      <div className="flex min-h-screen items-center justify-center bg-white p-6 text-zinc-900 dark:bg-[#09090B] dark:text-zinc-100">
        <div className="w-full max-w-lg border border-zinc-200 bg-zinc-50 p-6 dark:border-zinc-800 dark:bg-[#111113]">
          <div className="flex items-start gap-3">
            <AlertTriangle className="mt-0.5 h-5 w-5 shrink-0 text-red-500" aria-hidden="true" />
            <div className="min-w-0 flex-1">
              <h1 className="text-base font-semibold tracking-tight">Workbench Runtime Error</h1>
              <p className="mt-1.5 text-sm text-zinc-600 dark:text-zinc-400">
                An unhandled rendering error occurred. Your indexed documents and traces remain safely persisted in storage.
              </p>
              {this.state.error && (
                <pre className="mt-3 overflow-x-auto border border-zinc-200 bg-white p-3 font-mono text-xs text-red-600 dark:border-zinc-800 dark:bg-[#09090B] dark:text-red-400">
                  {this.state.error.message}
                </pre>
              )}
              <button
                type="button"
                onClick={this.handleReset}
                className="mt-4 inline-flex items-center gap-2 border border-zinc-300 bg-zinc-900 px-3.5 py-2 text-xs font-medium text-white transition-colors hover:bg-zinc-800 dark:border-zinc-700 dark:bg-zinc-100 dark:text-zinc-950 dark:hover:bg-zinc-200"
              >
                <RotateCcw className="h-3.5 w-3.5" aria-hidden="true" />
                Reload Workbench View
              </button>
            </div>
          </div>
        </div>
      </div>
    );
  }
}

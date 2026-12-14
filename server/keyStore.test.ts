import assert from 'node:assert/strict';
import test from 'node:test';
import {
  extractBearerToken,
  hashApiKeyFingerprint,
  maskApiKey,
  parseSessionCookie,
  SESSION_COOKIE_NAME,
  UserKeyVault,
  validateApiKeyFormat,
} from './keyStore.ts';

test('maskApiKey and hashApiKeyFingerprint hide raw key material deterministically', () => {
  const sample = 'AIzaSyFakeTestKey1234567890abcd';
  assert.equal(maskApiKey(sample), 'AIza••••abcd');
  assert.equal(maskApiKey('short'), '••••');

  const fp1 = hashApiKeyFingerprint(sample);
  const fp2 = hashApiKeyFingerprint(`  ${sample}  `);
  assert.equal(fp1, fp2);
  assert.equal(fp1.length, 16);
  assert.ok(!fp1.includes('AIza'));
});

test('validateApiKeyFormat rejects empty, short, and whitespace-containing keys', () => {
  assert.equal(validateApiKeyFormat('').valid, false);
  assert.equal(validateApiKeyFormat('too-short').valid, false);
  assert.equal(validateApiKeyFormat('AIzaSyValidPrefix WithSpace1234').valid, false);
  assert.equal(validateApiKeyFormat('AIzaSyValidKeyMaterial_1234567890').valid, true);
});

test('UserKeyVault saves, rotates on update, retrieves, and deletes keys cleanly', () => {
  const vault = new UserKeyVault(8, 60_000);
  const saved1 = vault.saveKey(null, 'AIzaSyFirstTestKey_0000000001');
  assert.equal(saved1.token.length, 64);
  assert.equal(saved1.hint, 'AIza••••0001');
  assert.equal(vault.getEntry(saved1.token)?.apiKey, 'AIzaSyFirstTestKey_0000000001');

  // Updating rotates token and invalidates the previous token
  const saved2 = vault.saveKey(saved1.token, 'AIzaSySecondTestKey_000000002');
  assert.notEqual(saved2.token, saved1.token);
  assert.equal(vault.getEntry(saved1.token), null);
  assert.equal(vault.getEntry(saved2.token)?.apiKey, 'AIzaSySecondTestKey_000000002');
  assert.equal(vault.size, 1);

  assert.equal(vault.removeKey(saved2.token), true);
  assert.equal(vault.getEntry(saved2.token), null);
  assert.equal(vault.size, 0);
});

test('parseSessionCookie and extractBearerToken validate strict 64-hex token format', () => {
  const validHex = 'a'.repeat(64);
  assert.equal(
    parseSessionCookie(`theme=dark; ${SESSION_COOKIE_NAME}=${validHex}; foo=bar`),
    validHex
  );
  assert.equal(parseSessionCookie(`${SESSION_COOKIE_NAME}=not-valid-token`), null);
  assert.equal(extractBearerToken(`Bearer ${validHex}`), validHex);
  assert.equal(extractBearerToken('Bearer short'), null);
});

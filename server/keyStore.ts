import crypto from 'node:crypto';
import { LruCache } from '../src/core/rag/structures.ts';

export const SESSION_COOKIE_NAME = 'strata_key_session';

export interface StoredKeyEntry {
  apiKey: string;
  hint: string;
  updatedAt: string;
}

export function maskApiKey(apiKey: string): string {
  const trimmed = apiKey.trim();
  if (trimmed.length <= 8) {
    return '••••';
  }
  const prefix = trimmed.slice(0, 4);
  const suffix = trimmed.slice(-4);
  return `${prefix}••••${suffix}`;
}

export function hashApiKeyFingerprint(apiKey: string): string {
  return crypto.createHash('sha256').update(apiKey.trim()).digest('hex').slice(0, 16);
}

export function validateApiKeyFormat(rawKey: string): { valid: boolean; reason?: string } {
  const trimmed = rawKey.trim();
  if (trimmed.length < 16) {
    return { valid: false, reason: 'API key looks too short (minimum 16 characters).' };
  }
  if (trimmed.length > 256) {
    return { valid: false, reason: 'API key exceeds maximum allowed length.' };
  }
  if (/[\s\u0000-\u001f\u007f]/.test(trimmed)) {
    return { valid: false, reason: 'API key cannot contain spaces or control characters.' };
  }
  return { valid: true };
}

export function parseSessionCookie(cookieHeader: string | undefined): string | null {
  if (!cookieHeader) return null;
  const parts = cookieHeader.split(';');
  for (let i = 0; i < parts.length; i++) {
    const idx = parts[i].indexOf('=');
    if (idx === -1) continue;
    const name = parts[i].slice(0, idx).trim();
    if (name === SESSION_COOKIE_NAME) {
      const val = parts[i].slice(idx + 1).trim();
      if (/^[a-f0-9]{64}$/i.test(val)) {
        return val;
      }
      return null;
    }
  }
  return null;
}

export function extractBearerToken(authHeader: string | undefined): string | null {
  if (!authHeader) return null;
  const match = /^Bearer\s+([a-f0-9]{64})$/i.exec(authHeader.trim());
  return match ? match[1] : null;
}

/**
 * Bounded in-memory server vault mapping opaque 256-bit session tokens to
 * user-supplied Gemini API keys. Raw keys never leave the server once saved.
 */
export class UserKeyVault {
  private readonly store: LruCache<string, StoredKeyEntry>;

  constructor(maxSessions = 256, ttlMs = 24 * 60 * 60 * 1000) {
    this.store = new LruCache<string, StoredKeyEntry>(maxSessions, ttlMs);
  }

  saveKey(existingToken: string | null, rawApiKey: string): {
    token: string;
    hint: string;
    updatedAt: string;
  } {
    const apiKey = rawApiKey.trim();
    // Always rotate session token on key update so stale tokens cannot linger
    if (existingToken) {
      this.store.delete(existingToken);
    }
    const token = crypto.randomBytes(32).toString('hex');
    const hint = maskApiKey(apiKey);
    const updatedAt = new Date().toISOString();
    this.store.set(token, { apiKey, hint, updatedAt });
    return { token, hint, updatedAt };
  }

  getEntry(token: string | null | undefined): StoredKeyEntry | null {
    if (!token) return null;
    return this.store.get(token) ?? null;
  }

  removeKey(token: string | null | undefined): boolean {
    if (!token) return false;
    return this.store.delete(token);
  }

  get size(): number {
    return this.store.size;
  }
}

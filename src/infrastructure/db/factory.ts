import { IndexedDbRepository } from './indexedDbRepository';
import type { IRagRepository } from './repository';
import { SupabasePgVectorRepository } from './supabasePgVectorRepository';

let cachedRepository: IRagRepository | null = null;

export function isSupabaseConfigured(): boolean {
  const url = import.meta.env.VITE_SUPABASE_URL;
  const key = import.meta.env.VITE_SUPABASE_ANON_KEY;
  return Boolean(typeof url === 'string' && url.trim().length > 0 && typeof key === 'string' && key.trim().length > 0);
}

export function getRagRepository(): IRagRepository {
  if (cachedRepository) return cachedRepository;

  const url = import.meta.env.VITE_SUPABASE_URL;
  const key = import.meta.env.VITE_SUPABASE_ANON_KEY;

  if (typeof url === 'string' && url.trim() && typeof key === 'string' && key.trim()) {
    cachedRepository = new SupabasePgVectorRepository(url.trim(), key.trim());
  } else {
    cachedRepository = new IndexedDbRepository();
  }

  return cachedRepository;
}

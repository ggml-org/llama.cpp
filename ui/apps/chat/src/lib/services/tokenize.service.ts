/**
 * TokenizeService - Counts tokens with a model's own tokenizer, through /tokenize
 *
 * Stateless; the context breakdown caches what it asks for.
 */

import { API_TOKENIZE } from '#lib/constants/index.ts';
import { apiPost } from '#lib/utils/index.ts';

export class TokenizeService {
	/**
	 * @param content - The text to count
	 * @param model - The model whose tokenizer counts it; a router needs it, a lone server ignores it
	 * @returns How many tokens the text takes
	 */
	static async count(content: string, model?: string | null): Promise<number> {
		const { tokens } = await apiPost<{ tokens: unknown[] }>(API_TOKENIZE, {
			content,
			...(model ? { model } : {})
		});

		return tokens.length;
	}
}

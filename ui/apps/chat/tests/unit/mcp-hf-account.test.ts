// The Hugging Face account signs in the Hub's MCP server, and only that one: what counts as the
// Hub's MCP endpoint fails closed, and the token never replaces an Authorization the user set.

import { isHuggingFaceMcpUrl } from '@ggml-org/llama-huggingface';
import { huggingFaceAccountHeaders } from '#lib/extensions/mcp/hf-account.ts';
import { describe, expect, it } from 'vitest';

const HUB = 'https://huggingface.co/mcp';
const TOKEN = 'hf_token';

describe('isHuggingFaceMcpUrl', () => {
	it('takes the Hub MCP endpoint, with a login or a bouquet', () => {
		expect(isHuggingFaceMcpUrl(HUB)).toBe(true);
		expect(isHuggingFaceMcpUrl('https://hf.co/mcp')).toBe(true);
		expect(isHuggingFaceMcpUrl(`${HUB}?login`)).toBe(true);
		expect(isHuggingFaceMcpUrl(`${HUB}?login&bouquet=search`)).toBe(true);
	});

	it('refuses anything else', () => {
		for (const url of [
			'http://huggingface.co/mcp',
			'https://huggingface.co/mcp/',
			'https://huggingface.co/mcp/other',
			'https://huggingface.co/',
			'https://evil.example/mcp',
			'https://huggingface.co.evil.example/mcp',
			'https://user@huggingface.co/mcp',
			'https://huggingface.co:8443/mcp',
			`${HUB}?gradio=owner/space`,
			`${HUB}?login&gradio=owner/space`,
			'not a url'
		]) {
			expect(isHuggingFaceMcpUrl(url), url).toBe(false);
		}
	});
});

describe('huggingFaceAccountHeaders', () => {
	const server = { url: HUB };

	it('signs the Hub in with the token as a Bearer', () => {
		expect(huggingFaceAccountHeaders(server, TOKEN)).toEqual({ Authorization: `Bearer ${TOKEN}` });
	});

	it('sends nothing without a token, or to any other server', () => {
		expect(huggingFaceAccountHeaders(server, null)).toBeUndefined();
		expect(
			huggingFaceAccountHeaders({ url: 'https://mcp.example.com/mcp' }, TOKEN)
		).toBeUndefined();
	});

	it('leaves an Authorization the user set alone', () => {
		expect(
			huggingFaceAccountHeaders({ ...server, headers: '{"authorization":"Bearer mine"}' }, TOKEN)
		).toBeUndefined();
		expect(huggingFaceAccountHeaders({ ...server, headers: '{"X-Other":"1"}' }, TOKEN)).toEqual({
			Authorization: `Bearer ${TOKEN}`
		});
	});
});

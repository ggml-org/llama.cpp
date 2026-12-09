import { MCP_RECONNECT } from '../src/constants.js';
import { MCPTransportType } from '../src/enums.js';
import { getMcpIconUrl, isValidMcpIconUri } from '../src/icons.js';
import { reconnectWithBackoff } from '../src/reconnect.js';
import { getResourceBlobContent, getResourceTextContent } from '../src/resources.js';
import { detectMcpTransportFromUrl } from '../src/transport.js';
import { afterEach, describe, expect, it, vi } from 'vitest';

describe('detectMcpTransportFromUrl', () => {
	it('reads the transport from the URL', () => {
		expect(detectMcpTransportFromUrl('wss://example.com/mcp')).toBe(MCPTransportType.WEBSOCKET);
		expect(detectMcpTransportFromUrl(' https://example.com/sse ')).toBe(MCPTransportType.SSE);
		expect(detectMcpTransportFromUrl('https://example.com/sse?key=1')).toBe(MCPTransportType.SSE);
		expect(detectMcpTransportFromUrl('https://example.com/mcp')).toBe(
			MCPTransportType.STREAMABLE_HTTP
		);
	});
});

describe('getMcpIconUrl', () => {
	it('only takes https: and data: icons of safe image types', () => {
		expect(isValidMcpIconUri('http://example.com/icon.png')).toBe(false);
		expect(isValidMcpIconUri('data:image/png;base64,AA==')).toBe(true);
		expect(
			getMcpIconUrl([
				{ src: 'http://example.com/a.png' },
				{ mimeType: 'text/html', src: 'https://example.com/b' },
				{ src: 'https://example.com/c.png' }
			])
		).toBe('https://example.com/c.png');
	});

	it('prefers the icon for the color scheme, and reads two theme-less icons as light and dark', () => {
		const themed = [
			{ src: 'https://example.com/light.png', theme: 'light' as const },
			{ src: 'https://example.com/dark.png', theme: 'dark' as const }
		];
		const pair = [{ src: 'https://example.com/1.png' }, { src: 'https://example.com/2.png' }];

		expect(getMcpIconUrl(themed, true)).toBe('https://example.com/dark.png');
		expect(getMcpIconUrl(pair, true)).toBe('https://example.com/2.png');
		expect(getMcpIconUrl(pair)).toBe('https://example.com/1.png');
		expect(getMcpIconUrl(undefined)).toBeNull();
	});
});

describe('resource content', () => {
	const contents = [
		{ text: 'one', uri: 'file:///a' },
		{ blob: 'AA==', mimeType: 'image/png', uri: 'file:///b' },
		{ text: 'two', uri: 'file:///c' }
	];

	it('joins the text parts and keeps the blobs', () => {
		expect(getResourceTextContent(contents)).toBe('one\n\ntwo');
		expect(getResourceBlobContent(contents)).toEqual([contents[1]]);
		expect(getResourceTextContent(null)).toBe('');
	});
});

describe('reconnectWithBackoff', () => {
	afterEach(() => vi.useRealTimers());

	it('waits, backs off after a failure, and resolves with the first success', async () => {
		vi.useFakeTimers();
		const onFailure = vi.fn();
		const attempt = vi.fn().mockRejectedValueOnce(new Error('down')).mockResolvedValue('connected');
		const result = reconnectWithBackoff(attempt, { cancelled: () => false, onFailure });

		await vi.advanceTimersByTimeAsync(MCP_RECONNECT.INITIAL_DELAY);
		expect(attempt).toHaveBeenCalledTimes(1);
		expect(onFailure).toHaveBeenCalledOnce();

		await vi.advanceTimersByTimeAsync(
			MCP_RECONNECT.INITIAL_DELAY * MCP_RECONNECT.BACKOFF_MULTIPLIER
		);
		await expect(result).resolves.toBe('connected');
	});

	it('stops without an attempt once cancelled', async () => {
		vi.useFakeTimers();
		const attempt = vi.fn();
		const result = reconnectWithBackoff(attempt, { cancelled: () => true });

		await vi.advanceTimersByTimeAsync(MCP_RECONNECT.INITIAL_DELAY);
		await expect(result).resolves.toBeUndefined();
		expect(attempt).not.toHaveBeenCalled();
	});
});

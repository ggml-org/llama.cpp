# Llama MCP

`@ggml-org/llama-mcp` is the [MCP](https://modelcontextprotocol.io) client of llama.cpp's frontend apps. It connects to MCP servers over Streamable HTTP, SSE or WebSocket, negotiates the stateless protocol and falls back to the session handshake on older servers, runs tools, prompts and resources, and signs in to servers that use OAuth, all from the browser.

It knows no app and no framework. The app keeps its own state (Llama Chat's `mcpStore` and sign-in flow are Svelte runes) and hands the client what it needs once.

| Entry                          | What it holds                                                                                          |
| ------------------------------ | ------------------------------------------------------------------------------------------------------ |
| `@ggml-org/llama-mcp`          | Plain TypeScript: connections, tools, prompts, resources and OAuth sign-in.                            |
| `@ggml-org/llama-mcp/logo.svg` | The MCP logo, drawn in the current text color, for the app to inline in its own markup (Vite: `?raw`). |

## Use

```ts
import { configureMcp, MCPService, watchSignInRequired } from '@ggml-org/llama-mcp';

configureMcp({
	clientInfo: { name: 'my-app', version: '1.0.0' },
	oauth: {
		clientName: 'My app',
		returnUrl: () => new URL('/', window.location.origin).href,
		storageKey: 'my-app.mcpOAuth'
	}
});

// told when a server needs a sign-in, and when it no longer does
watchSignInRequired((serverId, required) => console.log(serverId, required));

// the transport follows the URL unless the config names one
const connection = await MCPService.connect(
	'docs',
	{ url: 'https://example.com/mcp' },
	{
		onPhase: (phase, log) => console.log(phase, log.message)
	}
);
const result = await MCPService.callTool(connection, { arguments: {}, name: 'search' });
```

Beside the client it has the protocol's helpers an app needs around it: `detectMcpTransportFromUrl`, `getMcpIconUrl` (the spec's icon rules), `getResourceTextContent` and `getResourceBlobContent`, `findMcpSignInOffer` for a server that works without signing in but offers it (RFC 9728), `revokeMcpOAuthTokens` for sign-out (RFC 7009), and `reconnectWithBackoff` for a dropped server (`MCP_RECONNECT`).

A server the page cannot reach for CORS can go through a proxy, such as llama-server's `/cors-proxy`: pass `proxy` (its URL builder, path, header prefix and its own headers) and set `useProxy` on that server's config.

The SDK (`@modelcontextprotocol/client`) loads on the first connection or sign-in, so an app that bundles the client downloads it only when a server is used.

## Development

```sh
npm ci
npm run check
npm test
```

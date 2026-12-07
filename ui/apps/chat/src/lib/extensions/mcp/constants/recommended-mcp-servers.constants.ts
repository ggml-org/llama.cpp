import { HUGGING_FACE_MCP_URL, HUGGING_FACE_RECOMMENDED_MCP_ID } from '#lib/constants/index.ts';
import type { RecommendedMCPServer } from '#lib/extensions/mcp/types.ts';

// Suggested MCP servers shown as opt-in cards in the "Add MCP server" dialog.
// Rendering these cards never reaches the upstream domain - favicons come
// from local bundles in static/recommended-mcp/ and the URL is only used
// after the user clicks Add.
export const RECOMMENDED_MCP_SERVERS: RecommendedMCPServer[] = [
	{
		description: 'Search the web and fetch full page content as clean markdown.',
		iconUrlDark: '/recommended-mcp/exa-dark.svg',
		iconUrlLight: '/recommended-mcp/exa-light.svg',
		id: 'exa',
		name: 'Exa',
		url: 'https://mcp.exa.ai/mcp'
	},
	{
		description: 'Search and browse AI models, datasets, spaces, and docs on the Hugging Face Hub.',
		iconUrl: '/recommended-mcp/huggingface.ico',
		id: HUGGING_FACE_RECOMMENDED_MCP_ID,
		name: 'Hugging Face',
		url: HUGGING_FACE_MCP_URL
	},
	{
		description: 'Search repositories, issues, pull requests and interact with code on GitHub.',
		iconUrlDark: '/recommended-mcp/github-dark.png',
		iconUrlLight: '/recommended-mcp/github-light.png',
		id: 'github',
		name: 'GitHub',
		needsAuthorization: true,
		url: 'https://api.githubcopilot.com/mcp'
	},
	{
		description: 'Browse up-to-date documentation and code examples for libraries and frameworks.',
		iconUrl: '/recommended-mcp/context7.png',
		id: 'context7',
		name: 'Context7',
		url: 'https://mcp.context7.com/mcp'
	}
];

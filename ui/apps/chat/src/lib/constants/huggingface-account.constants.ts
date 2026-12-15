/**
 * What Llama Chat tells Hugging Face about itself when it signs in, which it does to share a
 * conversation as an agent trace.
 */

/** The scope that lets the Hub's MCP server act for the account: the MCP server's sign-in. */
export const HUGGING_FACE_MCP_SCOPE = 'read-mcp';
/**
 * What the sign-in is asked for: read the account, create datasets and commit traces to the
 * ones the app created, and let the Hub's MCP server act for it. `write-repos` is left out:
 * asked for, Hugging Face grants the sign-in no repository scope at all.
 */
export const HUGGING_FACE_SCOPES = [
	'openid',
	'profile',
	'contribute-repos',
	HUGGING_FACE_MCP_SCOPE
] as const;
/**
 * The scope a share cannot do without: creating a dataset and committing a trace. A sign-in
 * without it still signs in, for the Hub's MCP server.
 */
export const HUGGING_FACE_SHARE_SCOPE = 'contribute-repos';
/** The name the app registers under, shown on the Hugging Face authorization page. */
export const HUGGING_FACE_CLIENT_NAME = 'Llama Chat';
/** The app's icon, shown for it on Hugging Face (@ggml-org/llama-brand, from npm's CDN). */
export const HUGGING_FACE_LOGO_URL =
	'https://cdn.jsdelivr.net/npm/@ggml-org/llama-brand@0.1.0/logo/svg/app/web/maskable-icon-512x512.svg';
/** The dataset a first share suggests, under the account's name. */
export const HUGGING_FACE_DEFAULT_DATASET_NAME = 'llama-chat-traces';
/** How long a finished sign-in popup waits to close itself before saying it can be closed. */
export const HUGGING_FACE_POPUP_CLOSE_GRACE_MS = 400;

/** The Hub's MCP server, as the add dialog recommends it: the Hugging Face MCP server. */
export const HUGGING_FACE_MCP_URL = 'https://huggingface.co/mcp';
/** Its entry among the recommended MCP servers, which has its icon and description. */
export const HUGGING_FACE_RECOMMENDED_MCP_ID = 'huggingface';

/** The Hub's MCP server as a card shows it: the add dialog's recommendation and the share dialog. */
export const HUGGING_FACE_MCP_SERVER = {
	description: 'Search and browse AI models, datasets, spaces, and docs on the Hugging Face Hub.',
	iconUrl: '/recommended-mcp/huggingface.ico',
	name: 'Hugging Face',
	url: HUGGING_FACE_MCP_URL
} as const;

/** What the share dialog and the sign-in say for the app: they are about a conversation. */
export const CONVERSATION_SHARE_TEXT = {
	commitMessage: (name: string) => `Add trace: ${name}`,
	CONNECT: 'Add Hugging Face MCP server',
	/** What the Hugging Face MCP server adds to the sign-in, on its card in the share dialog. */
	CONNECT_BENEFITS: [
		'Search models, datasets, Spaces and docs from a chat',
		'See model details and avatars, and discover models on the Hub'
	],
	CONNECT_HINT: 'Add it to use the same sign-in in your chats.',
	CONVERSATION_NOT_FOUND: 'Conversation not found.',
	LINK_COPIED: 'Link copied',
	MANAGE: 'Open MCP servers',
	MANAGE_HINT:
		'Your Hugging Face MCP server uses the same sign-in. Sign in, or give the server an access token that can write.',
	messageCount: (count: number) => (count === 1 ? '1 message' : `${count} messages`),
	SCOPE_ALL: 'Whole conversation',
	SCOPE_UP_TO_MESSAGE: 'Up to this message',
	SHARED: 'Conversation shared to Hugging Face',
	SIGN_IN: 'Sign in with Hugging Face',
	SIGN_IN_CANCEL: 'Cancel',
	SIGN_IN_HINT: 'Sign in with Hugging Face to share.',
	SIGN_IN_PENDING: 'Finish signing in on the Hugging Face page.',
	subject: (name: string) => `"${name}"`,
	SUBJECT_FALLBACK: 'this conversation'
} as const;

export const HUGGING_FACE_SIGN_IN_TEXT = {
	CLOSE_WINDOW: 'You can close this window.',
	FAILED: 'The sign-in failed.',
	SIGNED_IN: 'Signed in to Hugging Face'
} as const;

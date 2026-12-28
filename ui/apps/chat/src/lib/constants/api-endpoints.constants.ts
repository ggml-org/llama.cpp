export const API_MODELS = {
	/** Download a model from HuggingFace (ROUTER mode, POST) or cancel/remove it (DELETE) */
	DELETE: '/models',
	DOWNLOAD: '/models',
	LIST: '/v1/models',
	LOAD: '/models/load',
	SSE: '/models/sse',
	UNLOAD: '/models/unload'
};

// chat completion routes, the control route drives realtime inference (e.g. end reasoning)
export const API_CHAT = {
	COMPLETIONS: './v1/chat/completions',
	CONTROL: './v1/chat/completions/control'
};

// slot introspection, requires the --slots flag on the server
export const API_SLOTS = {
	LIST: './slots'
};

// counts the tokens of a text with a model's tokenizer; in router mode the body names the model
export const API_TOKENIZE = '/tokenize';

export const API_TOOLS = {
	EXECUTE: '/tools',
	LIST: '/tools'
};

// the background tasks of a conversation: `POST` moves a running command to the background,
// `DELETE` stops one, and both answer with the task they changed
export const API_TOOLS_TASKS = {
	EVENTS: '/tools/tasks/events',
	OUTPUT: '/tools/tasks/output',
	TASKS: '/tools/tasks'
};

// resumable stream routes, the conv::model identity travels as the conv_id query param
// because model names can contain slashes that a path segment cannot carry
// resume retry cadence while the owning model is still loading (server answers 503)
export const STREAM_RESUME_RETRY_MS = 2000;

// how often a stream that dropped mid-reply is rejoined before the reply is given up on. A
// phone that wakes from a locked screen has no network for its first seconds, so one try is
// not enough; each wait is STREAM_RESUME_RETRY_MS longer than the one before
export const STREAM_RESUME_MAX_ATTEMPTS = 6;

// the answers to a resume that mean the session is gone for good, so no retry helps
export const STREAM_RESUME_GONE_STATUSES: readonly number[] = [404, 410];

export const API_STREAM = {
	BASE: './v1/stream',
	LOOKUP: './v1/streams/lookup'
};

// query params for the resumable stream routes
export const STREAM_QUERY_PARAMS = {
	CONV_ID: 'conv_id',
	FROM: 'from'
} as const;

/** CORS proxy endpoint path */
export const CORS_PROXY_ENDPOINT = '/cors-proxy';

/** The settings llama-server keeps in ~/.config/llama/ui.json: `GET` reads `{ writable, path?, settings? }`, `POST` writes them */
export const API_STORAGE_SETTINGS = '/storage/settings';

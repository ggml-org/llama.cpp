/**
 * STORES
 *
 * Reactive Svelte runes state layer. Stores own application state and
 * expose it as plain Svelte 5 runes (`$state`, `$derived`, `$effect`),
 * consumed by components, routes, hooks and services.
 *
 * Import from this barrel in leaf consumers:
 *
 * ```ts
 * import { chatStore, modelsStore } from '#lib/stores/index.ts';
 * ```
 *
 * Store modules keep direct imports between each other (and from services/
 * utils they depend on) to avoid circular dependency chains.
 *
 * Each store below documents its primary responsibility.
 */

// CHAT / MESSAGING
export { chatStore } from './chat/index.svelte';

export { draftMessagesStore } from './chat/drafts.svelte';

// CONVERSATION TABS
export { tabsStore } from './tabs.svelte';

// CONTEXT STATS (active conversation context window usage)
export { contextStatsStore } from './chat/context-stats.svelte';

// AGENTIC (multi-turn tool orchestration)
export { agenticStore } from './agentic/index.svelte';

// CONVERSATION MEDIA (one slideshow of the thread's images, audio and video)
export { mediaGalleryStore } from './media-gallery.svelte';

// BACKGROUND TASKS (commands llama-server keeps running for a conversation, e.g. dev servers)
export { backgroundTasksStore } from './background-tasks.svelte';

// CONVERSATIONS
export { sidebarDragStore } from './sidebar-drag.svelte';
export { conversationsStore } from './conversations/index.svelte';

// MCP
export { mcpStore } from './mcp/index.svelte';

// GROUPS (named sidebar sections for chats)
export { groupsStore } from './groups.svelte';

// HUGGING FACE ACCOUNT (sharing conversations as traces)
export { huggingFace } from './huggingface.svelte';

// MODELS
export { modelsStore } from './models/index.svelte';

// MODELS DISCOVER (HuggingFace browse state for the discover dialog)
export { modelsDiscoverStore } from './models-discover/index.svelte';

// SERVER
export { serverStore } from './llama-server.svelte';

// UI / LAYOUT
export { uiStore } from './ui.svelte';

// SETTINGS / UI PREFERENCES
export { settingsStore } from './settings/index.svelte';

export { permissionsStore } from './permissions.svelte';

// TOOLS
export { toolsStore } from './tools.svelte';

// VOICE (which model does what, and transcripts of voice messages on their way)
export { voiceStore } from './voice.svelte';
export { voiceTranscriptsStore } from './voice-transcripts.svelte';

// ENVIRONMENT / META
export { versionStore } from './version.svelte';

export { deviceStore } from './device.svelte';

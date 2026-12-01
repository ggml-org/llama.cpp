import { DEFAULT_AGENTIC_CONFIG } from './agentic.constants';
import { AGENTIC_ENABLED } from './app.constants';
import { CLI_FLAGS } from './cli-flags.constants';
import { COMPACTION } from './compaction.constants';
import { DEFAULT_MCP_CONFIG } from './mcp.constants';
import { SETTINGS_KEYS } from './settings-keys.constants';
import { PDF_RENDERING } from './supported-file-types.constants';
import { TITLE_GENERATION } from './title-generation.constants';
import { VOICE_TRANSCRIPTION_MODEL_AUTO } from './voice.constants';
import { FILE_GLOB_SEARCH_PICKERS } from './working-directory.constants';
import { TOOL_CALL_SHOWN_ARG_DEFAULT } from '@ggml-org/llama-harness';
import { VOICE_MICROPHONE_AUTO } from '@ggml-org/llama-voice';
import AudioLines from '@lucide/svelte/icons/audio-lines';
import Code from '@lucide/svelte/icons/code';
import Database from '@lucide/svelte/icons/database';
import Funnel from '@lucide/svelte/icons/funnel';
import ListRestart from '@lucide/svelte/icons/list-restart';
import Mic from '@lucide/svelte/icons/mic';
import Monitor from '@lucide/svelte/icons/monitor';
import Moon from '@lucide/svelte/icons/moon';
import PencilRuler from '@lucide/svelte/icons/pencil-ruler';
import SlidersVertical from '@lucide/svelte/icons/sliders-vertical';
import Sun from '@lucide/svelte/icons/sun';
import TextCursorInput from '@lucide/svelte/icons/text-cursor-input';
import McpLogo from '#lib/components/app/mcp/McpLogo.svelte';
import { SettingsPlatform, SyncableParameterType, VoiceInputMode } from '#lib/enums/index.ts';
import { SettingsFieldType } from '#lib/enums/settings.enums.ts';
import { ColorMode } from '#lib/enums/ui.enums.ts';
import type {
	SettingsConfigValue,
	SettingsEntry,
	SettingsFieldConfig,
	SettingsSection,
	SettingsSectionEntry
} from '#lib/types/index.ts';

/** Settings sections — slug is the routing identity, title is the display label. */
export const SETTINGS_SECTIONS = {
	// the plain chat's way into every other setting; no registry section of its own
	ADVANCED: { slug: 'advanced', title: 'Advanced' },
	AGENTIC: { slug: 'agentic', title: 'Agent' },
	COMPOSER: { slug: 'composer', title: 'Composer' },
	DEVELOPER: { slug: 'developer', title: 'Developer' },
	DISPLAY: { slug: 'display', title: 'Display' },
	// the slug stays: it is the routing identity, the title is what the user reads
	EXTENSIONS: { slug: 'extensions', title: 'MCP' },
	GENERAL: { slug: 'general', title: 'General' },
	IMPORT_EXPORT: { slug: 'import-export', title: 'Import/Export' },
	MESSAGES: { slug: 'messages', title: 'Messages' },
	MODELS: { slug: 'models', title: 'Models' },
	SAMPLING_PENALTIES: { slug: 'sampling-penalties', title: 'Sampling & Penalties' },
	TOOLS: { slug: 'tools', title: 'Tools' },
	VOICE: { slug: 'voice', title: 'Voice' }
} as const;

export const SETTINGS_SECTION_SLUGS = {
	ADVANCED: SETTINGS_SECTIONS.ADVANCED.slug,
	AGENTIC: SETTINGS_SECTIONS.AGENTIC.slug,
	COMPOSER: SETTINGS_SECTIONS.COMPOSER.slug,
	DEVELOPER: SETTINGS_SECTIONS.DEVELOPER.slug,
	DISPLAY: SETTINGS_SECTIONS.DISPLAY.slug,
	EXTENSIONS: SETTINGS_SECTIONS.EXTENSIONS.slug,
	GENERAL: SETTINGS_SECTIONS.GENERAL.slug,
	IMPORT_EXPORT: SETTINGS_SECTIONS.IMPORT_EXPORT.slug,
	MESSAGES: SETTINGS_SECTIONS.MESSAGES.slug,
	MODELS: SETTINGS_SECTIONS.MODELS.slug,
	SAMPLING_PENALTIES: SETTINGS_SECTIONS.SAMPLING_PENALTIES.slug,
	TOOLS: SETTINGS_SECTIONS.TOOLS.slug,
	VOICE: SETTINGS_SECTIONS.VOICE.slug
} as const;

export const SETTINGS_SECTION_TITLES = {
	ADVANCED: SETTINGS_SECTIONS.ADVANCED.title,
	AGENTIC: SETTINGS_SECTIONS.AGENTIC.title,
	COMPOSER: SETTINGS_SECTIONS.COMPOSER.title,
	DEVELOPER: SETTINGS_SECTIONS.DEVELOPER.title,
	DISPLAY: SETTINGS_SECTIONS.DISPLAY.title,
	EXTENSIONS: SETTINGS_SECTIONS.EXTENSIONS.title,
	GENERAL: SETTINGS_SECTIONS.GENERAL.title,
	IMPORT_EXPORT: SETTINGS_SECTIONS.IMPORT_EXPORT.title,
	MESSAGES: SETTINGS_SECTIONS.MESSAGES.title,
	MODELS: SETTINGS_SECTIONS.MODELS.title,
	SAMPLING_PENALTIES: SETTINGS_SECTIONS.SAMPLING_PENALTIES.title,
	TOOLS: SETTINGS_SECTIONS.TOOLS.title,
	VOICE: SETTINGS_SECTIONS.VOICE.title
} as const;

export const SETTINGS_REGISTRY: SettingsSectionEntry[] = [
	// General
	{
		icon: SlidersVertical,
		settings: [
			{
				defaultValue: ColorMode.SYSTEM,
				help: 'Choose the color theme for the interface. You can choose between System (follows your device settings), Light, or Dark.',
				isEssential: true,
				key: SETTINGS_KEYS.THEME,
				label: 'Theme',
				options: [
					{ icon: Monitor, label: 'System', value: ColorMode.SYSTEM },
					{ icon: Sun, label: 'Light', value: ColorMode.LIGHT },
					{ icon: Moon, label: 'Dark', value: ColorMode.DARK }
				],
				type: SettingsFieldType.SELECT
			},
			{
				defaultValue: '',
				help: `Set the API Key if you are using <code> ${CLI_FLAGS.API_KEY} </code> option for the server.`,
				isPrivate: true,
				key: SETTINGS_KEYS.API_KEY,
				label: 'API Key',
				type: SettingsFieldType.INPUT
			},
			{
				defaultValue: false,
				help: 'Adds Models to the sidebar and "Manage models" to the model selector, to see, load and configure the models on the server.',
				key: SETTINGS_KEYS.SHOW_MODELS_MANAGER,
				label: 'Enable models manager',
				type: SettingsFieldType.CHECKBOX
			},
			{
				defaultValue: false,
				help: 'Fetch model details (avatars, context length, chat template) from the Hugging Face Hub API, and with the models manager on, let the search find models on the Hub to view and download.',
				key: SETTINGS_KEYS.USE_HUGGING_FACE_HUB,
				label: 'Use the Hugging Face Hub API',
				type: SettingsFieldType.CHECKBOX
			},
			{
				defaultValue: '',
				help: 'The starting message that defines how model should behave.',
				isEssential: true,
				key: SETTINGS_KEYS.SYSTEM_MESSAGE,
				label: 'System Message',
				placeholder:
					'You are a helpful assistant. Answer briefly and ask when something is unclear.',
				type: SettingsFieldType.TEXTAREA
			},
			{
				defaultValue: true,
				help: 'Display the system message at the top of each conversation.',
				key: SETTINGS_KEYS.SHOW_SYSTEM_MESSAGE,
				label: 'Show system message',
				standaloneField: false,
				type: SettingsFieldType.CHECKBOX
			},
			{
				defaultValue: 2500,
				help: 'On pasting long text, it will be converted to a file. You can control the file length by setting the value of this parameter. Value 0 means disable.',
				key: SETTINGS_KEYS.PASTE_LONG_TEXT_TO_FILE_LEN,
				label: 'Paste long text to file length',
				type: SettingsFieldType.INPUT
			},
			{
				defaultValue: true,
				help: 'Use Enter to send messages, and Shift + Enter or Ctrl/Cmd + Enter for new lines. When disabled, and always on a touch screen, Enter adds a line and Ctrl/Cmd + Enter sends.',
				isEssential: true,
				key: SETTINGS_KEYS.SEND_ON_ENTER,
				label: 'Send message on Enter',
				platform: SettingsPlatform.DESKTOP,
				type: SettingsFieldType.CHECKBOX
			},
			{
				defaultValue: false,
				help: 'Render the markdown in the message input as you write it: every line but the one you are on shows as it will look in the conversation. When disabled, the input shows the plain markdown text.',
				key: SETTINGS_KEYS.LIVE_MARKDOWN_PREVIEW,
				label: 'Live markdown preview in the message input',
				type: SettingsFieldType.CHECKBOX
			},
			{
				defaultValue: true,
				help: 'Show the microphone beside the send button while the message is empty, whenever voice input is available (see Voice).',
				key: SETTINGS_KEYS.AUTO_MIC_ON_EMPTY,
				label: 'Show microphone on empty input',
				type: SettingsFieldType.CHECKBOX
			},
			{
				defaultValue: false,
				help: 'Enable "Continue" button for assistant messages, including reasoning models.',
				isExperimental: true,
				key: SETTINGS_KEYS.ENABLE_CONTINUE_GENERATION,
				label: 'Enable "Continue" button',
				type: SettingsFieldType.CHECKBOX
			},
			{
				defaultValue: true,
				help: 'Choose how conversation titles are generated. The first non-empty line uses a fast deterministic rule; the LLM option uses a model-generated title from the first message exchange.',
				key: SETTINGS_KEYS.TITLE_GENERATION_USE_FIRST_LINE,
				label: 'Conversation title',
				radioOptions: [
					{
						key: SETTINGS_KEYS.TITLE_GENERATION_USE_FIRST_LINE,
						label: 'Use first non-empty line for the conversation title',
						value: 'firstLine'
					},
					{
						isExperimental: true,
						key: SETTINGS_KEYS.TITLE_GENERATION_USE_LLM,
						label: 'Generate title with LLM',
						value: 'llm'
					}
				],
				type: SettingsFieldType.RADIO
			},
			{
				defaultValue: TITLE_GENERATION.DEFAULT_PROMPT,
				dependsOn: SETTINGS_KEYS.TITLE_GENERATION_USE_LLM,
				help: 'Optional template for the title generation prompt. Use {{USER}} for the user message and {{ASSISTANT}} for the assistant message.',
				key: SETTINGS_KEYS.TITLE_GENERATION_PROMPT,
				label: 'LLM title generation prompt',
				type: SettingsFieldType.TEXTAREA
			},
			{
				defaultValue: false,
				help: 'Counterpart of the conversation title radio; stored and synced without a dedicated UI field.',
				key: SETTINGS_KEYS.TITLE_GENERATION_USE_LLM,
				label: 'Generate title with LLM',
				standaloneField: false,
				type: SettingsFieldType.CHECKBOX
			},
			{
				defaultValue: COMPACTION.DEFAULT_PROMPT,
				help: 'Optional override for the instruction sent to the model when compacting a conversation.',
				key: SETTINGS_KEYS.COMPACTION_PROMPT,
				label: 'Compaction prompt',
				type: SettingsFieldType.TEXTAREA
			},
			{
				defaultValue: COMPACTION.DEFAULT_PRESERVED_STEPS,
				help: `Last steps a compaction keeps as written after the summary: a user message, or an assistant message with its tool results. Past ${COMPACTION.RETAINED_CONTEXT_PERCENT}% of the model context, the older ones are summarized too.`,
				isPositiveInteger: true,
				key: SETTINGS_KEYS.COMPACTION_PRESERVED_STEPS,
				label: 'Compaction preserved steps',
				type: SettingsFieldType.INPUT
			},
			{
				defaultValue: false,
				help: 'When copying a message with text attachments, combine them into a single plain text string instead of a special format that can be pasted back as attachments.',
				key: SETTINGS_KEYS.COPY_TEXT_ATTACHMENTS_AS_PLAIN_TEXT,
				label: 'Copy text attachments as plain text',
				type: SettingsFieldType.CHECKBOX
			},
			{
				defaultValue: true,
				help: 'Parse PDF as image instead of text. Automatically falls back to text processing for non-vision models.',
				key: SETTINGS_KEYS.PDF_AS_IMAGE,
				label: 'Parse PDF as image',
				type: SettingsFieldType.CHECKBOX
			},
			{
				defaultValue: PDF_RENDERING.DEFAULT_DPI,
				dependsOn: SETTINGS_KEYS.PDF_AS_IMAGE,
				help: 'Pixels per inch each PDF page renders as when it is parsed as images. 108 is the default; 216 is a good fit for dense tables.',
				isPositiveInteger: true,
				key: SETTINGS_KEYS.PDF_DPI,
				label: 'PDF image DPI',
				max: PDF_RENDERING.MAX_DPI,
				min: PDF_RENDERING.MIN_DPI,
				placeholder: String(PDF_RENDERING.DEFAULT_DPI),
				type: SettingsFieldType.INPUT
			},
			{
				defaultValue: 0,
				help: 'Images larger than this will be resized before sending to server. Set to 0 to disable.',
				key: SETTINGS_KEYS.MAX_IMAGE_RESOLUTION,
				label: 'Maximum image resolution (megapixels)',
				type: SettingsFieldType.INPUT
			}
		],
		slug: SETTINGS_SECTION_SLUGS.GENERAL,
		title: SETTINGS_SECTION_TITLES.GENERAL
	},
	// Display
	{
		icon: Monitor,
		settings: [
			{
				defaultValue: true,
				help: 'Speed and token counts under each reply.',
				isEssential: true,
				key: SETTINGS_KEYS.SHOW_MESSAGE_STATS,
				label: 'Show statistics',
				type: SettingsFieldType.CHECKBOX
			},
			{
				defaultValue: false,
				dependsOn: SETTINGS_KEYS.SHOW_MESSAGE_STATS,
				help: 'Display per-turn statistics (tokens, duration) under each turn in agentic responses. Shown only when "Show statistics" is on.',
				key: SETTINGS_KEYS.SHOW_AGENTIC_TURN_STATS,
				label: 'Show statistics for individual agentic turns',
				type: SettingsFieldType.CHECKBOX
			},
			{
				defaultValue: false,
				dependsOn: SETTINGS_KEYS.SHOW_MESSAGE_STATS,
				help: 'Keep the generation statistics under every message in view. When off, they show under the latest exchange and appear on earlier messages when you point at them. Message actions always work that way.',
				key: SETTINGS_KEYS.ALWAYS_SHOW_MESSAGE_STATS,
				label: 'Always show message statistics',
				type: SettingsFieldType.CHECKBOX
			},
			{
				defaultValue: false,
				help: 'Expand thought process by default when generating messages.',
				key: SETTINGS_KEYS.SHOW_THOUGHT_IN_PROGRESS,
				label: 'Show thought in progress',
				type: SettingsFieldType.CHECKBOX
			},
			{
				defaultValue: false,
				help: 'Expand tool call details while the call is being generated and executed, and collapse them again once its result is in. Mirrors "Show thought in progress". Tool calls you expand or collapse by hand keep your choice.',
				key: SETTINGS_KEYS.SHOW_TOOL_CALL_IN_PROGRESS,
				label: 'Show tool call in progress',
				type: SettingsFieldType.CHECKBOX
			},
			{
				defaultValue: false,
				help: 'Keep tool call details expanded after completion. Takes precedence over "Show tool call in progress", which only covers the in-flight phases.',
				key: SETTINGS_KEYS.ALWAYS_SHOW_TOOL_CALL_CONTENT,
				label: 'Always show tool call content',
				type: SettingsFieldType.CHECKBOX
			},
			{
				defaultValue: TOOL_CALL_SHOWN_ARG_DEFAULT,
				help: 'A tool call\'s line shows this argument when the call has it, for any tool, built-in or MCP. Calls without it read as a plain sentence, e.g. "Read package.json". Settings > Tools can pick another argument for each tool. Leave it empty to always use the sentence.',
				key: SETTINGS_KEYS.TOOL_CALL_SHOWN_ARG,
				label: 'Tool call argument to show',
				placeholder: 'None',
				type: SettingsFieldType.INPUT
			},
			{
				defaultValue: true,
				help: 'Render user messages using markdown formatting in the chat. Turn this off to keep a message exactly as typed; @-mention badges show either way.',
				key: SETTINGS_KEYS.RENDER_USER_CONTENT_AS_MARKDOWN,
				label: 'Render user content as Markdown',
				type: SettingsFieldType.CHECKBOX
			},
			{
				defaultValue: true,
				help: 'Render the reasoning/thinking block content as formatted Markdown instead of plain text.',
				key: SETTINGS_KEYS.RENDER_THINKING_AS_MARKDOWN,
				label: 'Render thinking as Markdown',
				type: SettingsFieldType.CHECKBOX
			},
			{
				defaultValue: false,
				help: 'Always display code blocks at their full natural height, overriding any height limits.',
				key: SETTINGS_KEYS.FULL_HEIGHT_CODE_BLOCKS,
				label: 'Use full height code blocks',
				type: SettingsFieldType.CHECKBOX
			},
			{
				defaultValue: false,
				help: 'Stop the view from following new content while messages stream, so you control the viewport position yourself.',
				key: SETTINGS_KEYS.DISABLE_AUTO_SCROLL,
				label: 'Disable automatic scroll',
				type: SettingsFieldType.CHECKBOX
			},
			{
				defaultValue: true,
				help: 'On desktop, keep a one-line message on the same row as the + button, the model selector and the send button. A second line, or a line too long for the row, brings back the two-row form.',
				key: SETTINGS_KEYS.SINGLE_ROW_CHAT_FORM,
				label: 'Single-row chat form for short messages',
				platform: SettingsPlatform.DESKTOP,
				type: SettingsFieldType.CHECKBOX
			},
			{
				defaultValue: false,
				help: 'Always keep the sidebar visible on desktop instead of auto-hiding it.',
				key: SETTINGS_KEYS.ALWAYS_SHOW_SIDEBAR_ON_DESKTOP,
				label: 'Always show sidebar on desktop',
				platform: SettingsPlatform.DESKTOP,
				type: SettingsFieldType.CHECKBOX
			},
			{
				defaultValue: false,
				help: 'Show open chats as browser-style tabs above the conversation, one per open chat. When disabled, only one chat is shown at a time.',
				key: SETTINGS_KEYS.CONVERSATION_TABS,
				label: 'Conversation tabs',
				platform: SettingsPlatform.DESKTOP,
				type: SettingsFieldType.CHECKBOX
			},
			{
				defaultValue: false,
				help: 'Display full raw model identifiers (e.g. "ggml-org/GLM-4.7-Flash-GGUF:Q8_0") instead of parsed names with badges.',
				key: SETTINGS_KEYS.SHOW_RAW_MODEL_NAMES,
				label: 'Show raw model names',
				type: SettingsFieldType.CHECKBOX
			},
			{
				defaultValue: false,
				help: 'Keep the quantization (e.g. Q8_0, Q4_K_M) on the model shown in the selector button. The models list and the models manager always show it.',
				key: SETTINGS_KEYS.SHOW_MODEL_QUANTIZATION,
				label: 'Show quantization in the models selector button',
				lockedBy: SETTINGS_KEYS.SHOW_RAW_MODEL_NAMES,
				type: SettingsFieldType.CHECKBOX
			},
			{
				defaultValue: true,
				help: 'Display model tags (e.g. "vision", "reasoning") next to model names throughout the interface.',
				key: SETTINGS_KEYS.SHOW_MODEL_TAGS,
				label: 'Show model tags',
				lockedBy: SETTINGS_KEYS.SHOW_RAW_MODEL_NAMES,
				type: SettingsFieldType.CHECKBOX
			},
			{
				defaultValue: false,
				help: 'Show the modality and capability icons (vision, audio, reasoning, tools) on the models selector rows.',
				key: SETTINGS_KEYS.SHOW_MODEL_CAPABILITIES_IN_SELECTOR,
				label: 'Show model modalities & capabilities in models selector',
				type: SettingsFieldType.CHECKBOX
			},
			{
				defaultValue: false,
				help: 'Keep the quantization and draft badges (e.g. Q8_0, MTP) on the model shown in the selector button. Off keeps the button to the model name alone; the badges stay in the list.',
				key: SETTINGS_KEYS.SHOW_MODEL_BADGES_IN_SELECTOR,
				label: 'Show draft badges in the models selector button',
				lockedBy: SETTINGS_KEYS.SHOW_RAW_MODEL_NAMES,
				type: SettingsFieldType.CHECKBOX
			},
			{
				defaultValue: false,
				help: 'The models selector list shows the parameters, quantization and drafts of each model. On, it also shows the rest of its badges: tags (e.g. "chat", "Instruct") and aliases.',
				key: SETTINGS_KEYS.SHOW_ALL_MODEL_BADGES_IN_SELECTOR,
				label: 'Show all model badges in models selector',
				lockedBy: SETTINGS_KEYS.SHOW_RAW_MODEL_NAMES,
				type: SettingsFieldType.CHECKBOX
			},
			{
				defaultValue: false,
				help: 'Display the organization name alongside model names in the models selector: its button, and the rows of its dropdown and sheet.',
				key: SETTINGS_KEYS.SHOW_MODEL_ORG_NAME,
				label: 'Show organization name in model selector',
				type: SettingsFieldType.CHECKBOX
			},
			{
				defaultValue: false,
				help: 'Keep organization names on a phone too, where the model selector is narrow. Applies only while organization names are always shown.',
				key: SETTINGS_KEYS.SHOW_MODEL_ORG_NAME_ON_MOBILE,
				label: 'Always show organization names on mobile',
				platform: SettingsPlatform.MOBILE,
				type: SettingsFieldType.CHECKBOX
			},
			{
				defaultValue: false,
				help: 'Display the current build version in the bottom-right corner of the interface.',
				key: SETTINGS_KEYS.SHOW_BUILD_VERSION,
				label: 'Show build version information',
				type: SettingsFieldType.CHECKBOX
			},
			{
				defaultValue: false,
				help: 'Display the full file system path inside file and folder @-mention badges instead of just the file or folder name.',
				key: SETTINGS_KEYS.SHOW_FULL_PATH_IN_MENTIONS,
				label: 'Show full path in mentions',
				type: SettingsFieldType.CHECKBOX
			},
			{
				defaultValue: true,
				help: 'Group models into families (e.g. "Qwen") in the model picker and the models manager. Turn it off to list every model on its own.',
				key: SETTINGS_KEYS.GROUP_MODELS_BY_FAMILY,
				label: 'Group models by family',
				type: SettingsFieldType.CHECKBOX
			}
		],
		slug: SETTINGS_SECTION_SLUGS.DISPLAY,
		title: SETTINGS_SECTION_TITLES.DISPLAY
	},
	// Voice: the transcription model picker lists the server's models (SettingsChatVoiceTab)
	{
		icon: Mic,
		settings: [
			{
				defaultValue: VoiceInputMode.AUTO,
				details:
					'Automatic sends your voice to a model that understands audio, as a voice message with its transcript, and turns it into text in the message input for any other model. Always dictate turns it into text for every model, so only the text reaches the chat.',
				help: 'How your voice reaches the chat.',
				key: SETTINGS_KEYS.VOICE_INPUT_MODE,
				label: 'Voice input',
				options: [
					{ icon: AudioLines, label: 'Automatic', value: VoiceInputMode.AUTO },
					{ icon: TextCursorInput, label: 'Always dictate', value: VoiceInputMode.DICTATION }
				],
				type: SettingsFieldType.SELECT
			},
			{
				defaultValue: VOICE_TRANSCRIPTION_MODEL_AUTO,
				details:
					'Automatic uses a model with audio input that is already loaded, so dictating loads nothing. Only models with audio input are listed. A model you pick is loaded when you dictate, alongside the chat model; a server that keeps one model at a time (--models-max 1) unloads the chat model to do it.',
				help: 'Turns speech into text for a chat model without audio input.',
				key: SETTINGS_KEYS.VOICE_TRANSCRIPTION_MODEL,
				label: 'Transcription model',
				standaloneField: false,
				type: SettingsFieldType.SELECT
			},
			{
				defaultValue: VOICE_MICROPHONE_AUTO,
				details:
					"Automatic takes the system's default microphone, unless that is a Bluetooth headset's: recording from it switches the headset to its call mode, which plays music in low quality, so the built-in microphone is used instead.",
				help: 'The microphone you record from.',
				key: SETTINGS_KEYS.VOICE_MICROPHONE,
				label: 'Microphone',
				standaloneField: false,
				type: SettingsFieldType.SELECT
			},
			{
				defaultValue: true,
				help: 'Write down what was said in each voice message, to read under its waveform. The chat model writes it, and a model without audio input gets it in place of the audio.',
				key: SETTINGS_KEYS.VOICE_TRANSCRIBE_MESSAGES,
				label: 'Transcribe voice messages',
				type: SettingsFieldType.CHECKBOX
			},
			{
				defaultValue: true,
				help: 'Raise quiet speech to a level the model hears well, up to eight times louder, so a quiet microphone or a voice from afar is still understood. Only speech is measured, never the silence around it, and loud speech is left as it is.',
				key: SETTINGS_KEYS.VOICE_BOOST,
				label: 'Boost quiet speech',
				type: SettingsFieldType.CHECKBOX
			},
			{
				defaultValue: false,
				help: 'Let the browser filter background noise out of what the microphone records. Off, the model gets the raw signal, which speech models take well.',
				key: SETTINGS_KEYS.VOICE_NOISE_SUPPRESSION,
				label: 'Noise suppression',
				type: SettingsFieldType.CHECKBOX
			},
			{
				defaultValue: false,
				help: 'Let the browser remove what your speakers play from the recording. It makes the system treat a recording as a call, which can lower or pause music and other sound while you record.',
				key: SETTINGS_KEYS.VOICE_ECHO_CANCELLATION,
				label: 'Echo cancellation',
				type: SettingsFieldType.CHECKBOX
			},
			{
				defaultValue: false,
				help: 'Let the browser even out how loud you sound. It fades the microphone in, so the first words of a recording can come out quiet.',
				key: SETTINGS_KEYS.VOICE_AUTO_GAIN,
				label: 'Automatic gain',
				type: SettingsFieldType.CHECKBOX
			},
			{
				defaultValue: '',
				help: 'The language you speak, as a two-letter code such as en or de, passed to the transcription. Leave it empty to let the model tell.',
				key: SETTINGS_KEYS.VOICE_TRANSCRIPTION_LANGUAGE,
				label: 'Transcription language',
				placeholder: 'Automatic',
				type: SettingsFieldType.INPUT
			}
		],
		slug: SETTINGS_SECTION_SLUGS.VOICE,
		title: SETTINGS_SECTION_TITLES.VOICE
	},
	// MCP Servers (non-UI config object)
	{
		icon: PencilRuler,
		settings: [
			{
				defaultValue: '[]',
				help: `Configure MCP servers as a JSON list. Edit them in the ${SETTINGS_SECTION_TITLES.EXTENSIONS} section.`,
				key: SETTINGS_KEYS.MCP_SERVERS,
				label: 'MCP servers',
				standaloneField: false,
				type: SettingsFieldType.INPUT
			},
			{
				defaultValue: '{}',
				help: 'Argument shown in the line of each tool, by tool name, as a JSON object. Use the Tools tab to edit.',
				key: SETTINGS_KEYS.TOOL_CALL_SHOWN_ARG_OVERRIDES,
				label: 'Tool call argument to show, per tool',
				standaloneField: false,
				type: SettingsFieldType.INPUT
			}
		],
		slug: SETTINGS_SECTION_SLUGS.TOOLS,
		title: SETTINGS_SECTION_TITLES.TOOLS
	},
	// Tools
	{
		icon: ListRestart,
		settings: [
			{
				defaultValue: true,
				help: 'Use your MCP servers in chats.',
				isEssential: true,
				key: SETTINGS_KEYS.ENABLE_MCP,
				label: 'Enable MCP',
				type: SettingsFieldType.CHECKBOX
			},
			{
				defaultValue: false,
				help: 'Summarize an agentic conversation once it reaches the budget below: before a message goes out, between the steps of a run, and when a run ends. A run that overflows the model context is compacted and runs again once.',
				key: SETTINGS_KEYS.AGENTIC_AUTO_COMPACT,
				label: 'Compact automatically',
				type: SettingsFieldType.CHECKBOX
			},
			{
				defaultValue: COMPACTION.DEFAULT_BUDGET_PERCENT,
				help: 'The percentage of the model context an agentic conversation may hold, keeping room for a response of Max tokens when that is set. Past it the conversation is compacted; below it nothing is summarized.',
				isPositiveInteger: true,
				key: SETTINGS_KEYS.AGENTIC_AUTO_COMPACT_BUDGET_PERCENT,
				label: 'Auto-compact context budget (%)',
				max: COMPACTION.MAX_BUDGET_PERCENT,
				min: COMPACTION.MIN_BUDGET_PERCENT,
				placeholder: `${COMPACTION.DEFAULT_BUDGET_PERCENT}`,
				type: SettingsFieldType.INPUT
			},
			{
				defaultValue: DEFAULT_AGENTIC_CONFIG.maxTurns,
				help: 'Maximum number of tool execution cycles before stopping (prevents infinite loops).',
				isPositiveInteger: true,
				key: SETTINGS_KEYS.AGENTIC_MAX_TURNS,
				label: 'Agentic turns',
				type: SettingsFieldType.INPUT
			},
			{
				defaultValue: DEFAULT_MCP_CONFIG.requestTimeoutSeconds,
				help: 'Timeout for individual MCP tool calls.',
				isPositiveInteger: true,
				key: SETTINGS_KEYS.MCP_REQUEST_TIMEOUT_SECONDS,
				label: 'MCP request timeout (seconds)',
				type: SettingsFieldType.INPUT
			},
			{
				defaultValue: FILE_GLOB_SEARCH_PICKERS.DEFAULT_SEARCH_DEPTH,
				help: 'How many directory levels below the working directory the @-mention file search descends. Larger values surface deeply nested files but take longer on large trees.',
				isPositiveInteger: true,
				key: SETTINGS_KEYS.MENTION_SEARCH_MAX_DEPTH,
				label: 'Mention search depth',
				max: FILE_GLOB_SEARCH_PICKERS.MAX_SEARCH_DEPTH,
				min: 1,
				placeholder: `${FILE_GLOB_SEARCH_PICKERS.DEFAULT_SEARCH_DEPTH}`,
				type: SettingsFieldType.INPUT
			}
		],
		slug: SETTINGS_SECTION_SLUGS.AGENTIC,
		title: SETTINGS_SECTION_TITLES.AGENTIC
	},
	// MCP: the servers, listed while Enable MCP is on
	{
		icon: McpLogo,
		settings: [],
		slug: SETTINGS_SECTION_SLUGS.EXTENSIONS,
		title: SETTINGS_SECTION_TITLES.EXTENSIONS
	},

	// Data: import and export
	{
		icon: Database,
		settings: [],
		slug: SETTINGS_SECTION_SLUGS.IMPORT_EXPORT,
		title: SETTINGS_SECTION_TITLES.IMPORT_EXPORT
	},
	// Sampling
	{
		icon: Funnel,
		settings: [
			{
				defaultValue: undefined,
				help: 'Controls the randomness of the generated text by affecting the probability distribution of the output tokens. Higher = more random, lower = more focused.',
				key: SETTINGS_KEYS.TEMPERATURE,
				label: 'Temperature',
				sync: {
					paramType: SyncableParameterType.NUMBER,
					serverKey: SETTINGS_KEYS.TEMPERATURE
				},
				type: SettingsFieldType.INPUT
			},
			{
				defaultValue: undefined,
				help: 'Addon for the temperature sampler. The added value to the range of dynamic temperature, which adjusts probabilities by entropy of tokens.',
				key: SETTINGS_KEYS.DYNATEMP_RANGE,
				label: 'Dynamic temperature range',
				sync: {
					paramType: SyncableParameterType.NUMBER,
					serverKey: SETTINGS_KEYS.DYNATEMP_RANGE
				},
				type: SettingsFieldType.INPUT
			},
			{
				defaultValue: undefined,
				help: 'Addon for the temperature sampler. Smoothes out the probability redistribution based on the most probable token.',
				key: SETTINGS_KEYS.DYNATEMP_EXPONENT,
				label: 'Dynamic temperature exponent',
				sync: {
					paramType: SyncableParameterType.NUMBER,
					serverKey: SETTINGS_KEYS.DYNATEMP_EXPONENT
				},
				type: SettingsFieldType.INPUT
			},
			{
				defaultValue: undefined,
				help: 'Keeps only k top tokens.',
				key: SETTINGS_KEYS.TOP_K,
				label: 'Top K',
				sync: { paramType: SyncableParameterType.NUMBER, serverKey: SETTINGS_KEYS.TOP_K },
				type: SettingsFieldType.INPUT
			},
			{
				defaultValue: undefined,
				help: 'Limits tokens to those that together have a cumulative probability of at least p',
				key: SETTINGS_KEYS.TOP_P,
				label: 'Top P',
				sync: { paramType: SyncableParameterType.NUMBER, serverKey: SETTINGS_KEYS.TOP_P },
				type: SettingsFieldType.INPUT
			},
			{
				defaultValue: undefined,
				help: 'Limits tokens based on the minimum probability for a token to be considered, relative to the probability of the most likely token.',
				key: SETTINGS_KEYS.MIN_P,
				label: 'Min P',
				sync: { paramType: SyncableParameterType.NUMBER, serverKey: SETTINGS_KEYS.MIN_P },
				type: SettingsFieldType.INPUT
			},
			{
				defaultValue: undefined,
				help: 'XTC sampler cuts out top tokens; this parameter controls the chance of cutting tokens at all. 0 disables XTC.',
				key: SETTINGS_KEYS.XTC_PROBABILITY,
				label: 'XTC probability',
				sync: {
					paramType: SyncableParameterType.NUMBER,
					serverKey: SETTINGS_KEYS.XTC_PROBABILITY
				},
				type: SettingsFieldType.INPUT
			},
			{
				defaultValue: undefined,
				help: 'XTC sampler cuts out top tokens; this parameter controls the token probability that is required to cut that token.',
				key: SETTINGS_KEYS.XTC_THRESHOLD,
				label: 'XTC threshold',
				sync: {
					paramType: SyncableParameterType.NUMBER,
					serverKey: SETTINGS_KEYS.XTC_THRESHOLD
				},
				type: SettingsFieldType.INPUT
			},
			{
				defaultValue: undefined,
				help: 'Sorts and limits tokens based on the difference between log-probability and entropy.',
				key: SETTINGS_KEYS.TYP_P,
				label: 'Typical P',
				sync: { paramType: SyncableParameterType.NUMBER, serverKey: SETTINGS_KEYS.TYP_P },
				type: SettingsFieldType.INPUT
			},
			{
				defaultValue: undefined,
				help: 'The maximum number of token per output. Use -1 for infinite (no limit).',
				key: SETTINGS_KEYS.MAX_TOKENS,
				label: 'Max tokens',
				sync: {
					paramType: SyncableParameterType.NUMBER,
					serverKey: SETTINGS_KEYS.MAX_TOKENS
				},
				type: SettingsFieldType.INPUT
			},
			{
				defaultValue: '',
				help: 'The order at which samplers are applied, in simplified way. Default is "top_k;typ_p;top_p;min_p;temperature": top_k->typ_p->top_p->min_p->temperature',
				key: SETTINGS_KEYS.SAMPLERS,
				label: 'Samplers',
				sync: { paramType: SyncableParameterType.STRING, serverKey: SETTINGS_KEYS.SAMPLERS },
				type: SettingsFieldType.INPUT
			},
			{
				defaultValue: false,
				help: 'Enable backend-based samplers. When enabled, supported samplers run on the accelerator backend for faster sampling.',
				key: SETTINGS_KEYS.BACKEND_SAMPLING,
				label: 'Backend sampling',
				type: SettingsFieldType.CHECKBOX
			},
			{
				defaultValue: undefined,
				help: 'Last n tokens to consider for penalizing repetition',
				key: SETTINGS_KEYS.REPEAT_LAST_N,
				label: 'Repeat last N',
				sync: {
					paramType: SyncableParameterType.NUMBER,
					serverKey: SETTINGS_KEYS.REPEAT_LAST_N
				},
				type: SettingsFieldType.INPUT
			},
			{
				defaultValue: undefined,
				help: 'Controls the repetition of token sequences in the generated text',
				key: SETTINGS_KEYS.REPEAT_PENALTY,
				label: 'Repeat penalty',
				sync: {
					paramType: SyncableParameterType.NUMBER,
					serverKey: SETTINGS_KEYS.REPEAT_PENALTY
				},
				type: SettingsFieldType.INPUT
			},
			{
				defaultValue: undefined,
				help: 'Limits tokens based on whether they appear in the output or not.',
				key: SETTINGS_KEYS.PRESENCE_PENALTY,
				label: 'Presence penalty',
				sync: {
					paramType: SyncableParameterType.NUMBER,
					serverKey: SETTINGS_KEYS.PRESENCE_PENALTY
				},
				type: SettingsFieldType.INPUT
			},
			{
				defaultValue: undefined,
				help: 'Limits tokens based on how often they appear in the output.',
				key: SETTINGS_KEYS.FREQUENCY_PENALTY,
				label: 'Frequency penalty',
				sync: {
					paramType: SyncableParameterType.NUMBER,
					serverKey: SETTINGS_KEYS.FREQUENCY_PENALTY
				},
				type: SettingsFieldType.INPUT
			},
			{
				defaultValue: undefined,
				help: 'DRY sampling reduces repetition in generated text even across long contexts. This parameter sets the DRY sampling multiplier.',
				key: SETTINGS_KEYS.DRY_MULTIPLIER,
				label: 'DRY multiplier',
				sync: {
					paramType: SyncableParameterType.NUMBER,
					serverKey: SETTINGS_KEYS.DRY_MULTIPLIER
				},
				type: SettingsFieldType.INPUT
			},
			{
				defaultValue: undefined,
				help: 'DRY sampling reduces repetition in generated text even across long contexts. This parameter sets the DRY sampling base value.',
				key: SETTINGS_KEYS.DRY_BASE,
				label: 'DRY base',
				sync: { paramType: SyncableParameterType.NUMBER, serverKey: SETTINGS_KEYS.DRY_BASE },
				type: SettingsFieldType.INPUT
			},
			{
				defaultValue: undefined,
				help: 'DRY sampling reduces repetition in generated text even across long contexts. This parameter sets the allowed length for DRY sampling.',
				key: SETTINGS_KEYS.DRY_ALLOWED_LENGTH,
				label: 'DRY allowed length',
				sync: {
					paramType: SyncableParameterType.NUMBER,
					serverKey: SETTINGS_KEYS.DRY_ALLOWED_LENGTH
				},
				type: SettingsFieldType.INPUT
			},
			{
				defaultValue: undefined,
				help: 'DRY sampling reduces repetition in generated text even across long contexts. This parameter sets DRY penalty for the last n tokens.',
				key: SETTINGS_KEYS.DRY_PENALTY_LAST_N,
				label: 'DRY penalty last N',
				sync: {
					paramType: SyncableParameterType.NUMBER,
					serverKey: SETTINGS_KEYS.DRY_PENALTY_LAST_N
				},
				type: SettingsFieldType.INPUT
			}
		],
		slug: SETTINGS_SECTION_SLUGS.SAMPLING_PENALTIES,
		title: SETTINGS_SECTION_TITLES.SAMPLING_PENALTIES
	},
	// Developer
	{
		icon: Code,
		settings: [
			{
				defaultValue: false,
				help: 'After each response, re-submit the conversation to pre-fill the server KV cache. Makes the next turn faster since the prompt is already encoded while you read the response.',
				key: SETTINGS_KEYS.PRE_ENCODE_CONVERSATION,
				label: 'Pre-fill KV cache after response',
				type: SettingsFieldType.CHECKBOX
			},
			{
				defaultValue: false,
				help: 'Send reasoning_format=none so the server returns thinking tokens inline instead of extracting them into a separate field.',
				key: SETTINGS_KEYS.DISABLE_REASONING_PARSING,
				label: 'Disable reasoning content parsing',
				type: SettingsFieldType.CHECKBOX
			},
			{
				defaultValue: false,
				help: 'Strip thinking from previous messages before sending. When off, thinking is sent back via the reasoning_content field so the model sees its own chain-of-thought across turns.',
				key: SETTINGS_KEYS.EXCLUDE_REASONING_FROM_CONTEXT,
				label: 'Exclude reasoning from context',
				type: SettingsFieldType.CHECKBOX
			},
			{
				defaultValue: false,
				help: 'Show toggle button to display messages as plain text instead of Markdown-formatted content',
				key: SETTINGS_KEYS.SHOW_RAW_OUTPUT_SWITCH,
				label: 'Enable raw output toggle',
				type: SettingsFieldType.CHECKBOX
			},
			{
				defaultValue: false,
				help: 'Pre-load nerdamer in the run_javascript sandbox for symbolic computation: simplify, diff, integrate, solve, and more.',
				key: SETTINGS_KEYS.SYMBOLIC_MATH_ENABLED,
				label: 'Symbolic math (nerdamer)',
				type: SettingsFieldType.CHECKBOX
			},
			{
				defaultValue: '',
				help: 'Custom JSON parameters to send to the API. Must be valid JSON format.',
				key: SETTINGS_KEYS.CUSTOM_JSON,
				label: 'Custom JSON',
				type: SettingsFieldType.TEXTAREA
			},
			{
				defaultValue: '',
				help: 'CSS injected into the page at runtime. Set it here, or ship it server side via the --ui-config customCss field.',
				key: SETTINGS_KEYS.CUSTOM_CSS,
				label: 'Custom CSS',
				type: SettingsFieldType.TEXTAREA
			}
		],
		slug: SETTINGS_SECTION_SLUGS.DEVELOPER,
		title: SETTINGS_SECTION_TITLES.DEVELOPER
	}
];

function getAllSettings(): SettingsEntry[] {
	const result: SettingsEntry[] = [];

	for (const section of SETTINGS_REGISTRY) {
		result.push(...section.settings);
	}

	return result;
}

/** Flat config object stored in localStorage. */
export const SETTING_CONFIG_DEFAULT: Record<string, SettingsConfigValue> = Object.fromEntries(
	getAllSettings().map((s) => [s.key, s.defaultValue])
) as Record<string, SettingsConfigValue>;

/** Help text for every setting (including non-UI). */
export const SETTING_CONFIG_INFO: Record<string, string> = Object.fromEntries(
	getAllSettings().map((s) => [s.key, s.help])
) as Record<string, string>;

/** The longer explanation of the settings that have one, for the info tooltip beside the title. */
export const SETTING_CONFIG_DETAILS: Record<string, string> = Object.fromEntries(
	getAllSettings().flatMap((s) => (s.details ? [[s.key, s.details]] : []))
);

/** Sidebar sections + field configs (as consumed by UI). */
function toSettingsSection(section: SettingsSectionEntry): SettingsSection {
	return {
		fields: section.settings
			.filter((s) => s.standaloneField !== false)
			.map((s) => ({
				dependsOn: s.dependsOn,
				details: s.details,
				help: s.help,
				isEssential: s.isEssential,
				isExperimental: s.isExperimental,
				isPositiveInteger: s.isPositiveInteger,
				isPrivate: s.isPrivate,
				key: s.key,
				label: s.label,
				lockedBy: s.lockedBy,
				max: s.max,
				min: s.min,
				options: s.options as SettingsFieldConfig['options'],
				placeholder: s.placeholder,
				platform: s.platform,
				radioOptions: s.radioOptions,
				type: s.type
			})),
		icon: section.icon,
		slug: section.slug,
		title: section.title
	};
}

/** Sidebar sections in custom display order (the registry array order). */
export const SETTINGS_CHAT_SECTIONS: SettingsSection[] = SETTINGS_REGISTRY.map(toSettingsSection);

/**
 * Sections that show without Advanced settings: General, which then lists the essential
 * settings of every section and holds the data's import and export, and the MCP servers, which
 * the Enable MCP switch beside them turns on.
 */
const ESSENTIAL_SECTION_SLUGS: readonly string[] = [
	SETTINGS_SECTION_SLUGS.GENERAL,
	SETTINGS_SECTION_SLUGS.EXTENSIONS
];
/** General lists the essential settings by kind: the choices, the switches, then the texts. */
const ESSENTIAL_TYPE_ORDER: readonly SettingsFieldType[] = [
	SettingsFieldType.SELECT,
	SettingsFieldType.CHECKBOX,
	SettingsFieldType.TEXTAREA
];
/** The switches that turn a whole feature of the app on, kept within easy reach. */
const FEATURE_KEYS: readonly string[] = [SETTINGS_KEYS.ENABLE_MCP];
const FIRST_LEVEL_FIELDS: SettingsFieldConfig[] = SETTINGS_CHAT_SECTIONS.flatMap(
	(section) => section.fields ?? []
).filter((field) => field.isEssential);

/** The feature switches, as General lists them under the essential settings. */
export const SETTINGS_FEATURE_FIELDS: SettingsFieldConfig[] = FIRST_LEVEL_FIELDS.filter((field) =>
	FEATURE_KEYS.includes(field.key)
);

/** The few settings most people change, from every section, as General lists them. */
export const SETTINGS_ESSENTIAL_FIELDS: SettingsFieldConfig[] = FIRST_LEVEL_FIELDS.filter(
	(field) => !FEATURE_KEYS.includes(field.key)
).sort((a, b) => ESSENTIAL_TYPE_ORDER.indexOf(a.type) - ESSENTIAL_TYPE_ORDER.indexOf(b.type));

/**
 * The sections to show: without the agentic features there are no server tools and no agent to
 * set up, which are in Tools and Agent. MCP shows while Enable MCP is on, for a plain chat too.
 */
export function settingsChatSections(
	agentic: boolean,
	mcpServersEnabled = true,
	showAdvanced = true
): SettingsSection[] {
	return SETTINGS_CHAT_SECTIONS.filter((section) => {
		if (!showAdvanced && !ESSENTIAL_SECTION_SLUGS.includes(section.slug)) return false;

		if (section.slug === SETTINGS_SECTION_SLUGS.EXTENSIONS) {
			return AGENTIC_ENABLED && mcpServersEnabled;
		}

		if (
			section.slug === SETTINGS_SECTION_SLUGS.TOOLS ||
			section.slug === SETTINGS_SECTION_SLUGS.AGENTIC
		) {
			return agentic;
		}

		return true;
	});
}

/** INPUT-type settings whose value is a number. */
export const NUMERIC_FIELDS = getAllSettings()
	.filter((s) => s.type === SettingsFieldType.INPUT && typeof s.defaultValue !== 'string')
	.map((s) => s.key) as readonly string[];

/** Numeric fields clamped to >= 1 and rounded. */
export const POSITIVE_INTEGER_FIELDS = getAllSettings()
	.filter((s) => s.isPositiveInteger)
	.map((s) => s.key) as readonly string[];

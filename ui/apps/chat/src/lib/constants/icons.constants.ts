/**
 * Icon and modality mappings for file types and models
 * Centralized configuration to ensure consistent icon usage across the app
 */

import { MODALITY_FLAG_KEYS, MODALITY_ORDER } from '@ggml-org/llama-ui/models';
import LoadFailedIcon from '@lucide/svelte/icons/circle-alert';
import DiscoverIcon from '@lucide/svelte/icons/compass';
import UnloadIcon from '@lucide/svelte/icons/eject';
import FileIcon from '@lucide/svelte/icons/file';
// not a microphone: that one is for recording and dictation
import AudioIcon from '@lucide/svelte/icons/file-headphone';
import FileTextIcon from '@lucide/svelte/icons/file-text';
import ImageIcon from '@lucide/svelte/icons/image';
import LoadingIcon from '@lucide/svelte/icons/loader-2';
import ModelIcon from '@lucide/svelte/icons/package';
import PauseDownloadIcon from '@lucide/svelte/icons/pause';
import ResumeDownloadIcon from '@lucide/svelte/icons/play';
import LoadIcon from '@lucide/svelte/icons/power';
import RetryIcon from '@lucide/svelte/icons/rotate-cw';
// the box with an arrow leaving it, not the three joined dots
import ShareIcon from '@lucide/svelte/icons/share';
import VideoIcon from '@lucide/svelte/icons/video';
import CancelLoadIcon from '@lucide/svelte/icons/x';
import { FileTypeCategory } from '#lib/enums/index.ts';
export {
	CAPABILITY_ICONS,
	CAPABILITY_LABELS,
	MODALITY_FLAG_KEYS,
	MODALITY_ICONS,
	MODALITY_LABELS,
	MODALITY_ORDER
} from '@ggml-org/llama-ui/models';

export const FILE_TYPE_ICONS = {
	[FileTypeCategory.AUDIO]: AudioIcon,
	[FileTypeCategory.IMAGE]: ImageIcon,
	[FileTypeCategory.PDF]: FileIcon,
	[FileTypeCategory.TEXT]: FileTextIcon,
	[FileTypeCategory.VIDEO]: VideoIcon
} as const;

/** The mark for a model, wherever one is listed. */
export const MODEL_ICON = ModelIcon;

/** Sharing something out of the app: every share action, button and dialog uses this one icon. */
export const SHARE_ICON = ShareIcon;

/** What sharing a conversation looks like as an action, on a message and in every conversation menu. */
export const SHARE_ACTION = { icon: SHARE_ICON, label: 'Share' } as const;

/** The mark for the Discover Models surface and its entry points. */
export const DISCOVER_ICON = DiscoverIcon;

/** Boolean flag a modality drives on the ModelModalities type. */
export type ModalityKey = (typeof MODALITY_FLAG_KEYS)[keyof typeof MODALITY_FLAG_KEYS];

/** Modality flags a model can carry, in display order. */
export const MODALITY_KEYS: ModalityKey[] = MODALITY_ORDER.map(
	(modality) => MODALITY_FLAG_KEYS[modality]
);

/** Icons of the download control a manager row shows while it downloads. */
export const MODEL_DOWNLOAD_ICONS = {
	pause: PauseDownloadIcon,
	resume: ResumeDownloadIcon
} as const;

/** Icons the model load control shows for its states and actions. */
export const MODEL_LOAD_ICONS = {
	cancel: CancelLoadIcon,
	failed: LoadFailedIcon,
	load: LoadIcon,
	loading: LoadingIcon,
	retry: RetryIcon,
	unload: UnloadIcon
} as const;

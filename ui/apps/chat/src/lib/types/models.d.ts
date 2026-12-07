import type {
	ModelDownloadProgress as LlamaUiModelDownloadProgress,
	ModelModalities
} from '@ggml-org/llama-ui/models';
import type { ModelSidecar } from '#lib/constants/model-id.constants.ts';
import type { ApiModelDataEntry, ApiModelDetails, ApiModelLoadStage } from '#lib/types/api.js';

export type { ModelModalities } from '@ggml-org/llama-ui/models';

export interface ModelCapabilities {
	reasoning: boolean;
	tools: boolean;
}

export interface ModelOption {
	id: string;
	name: string;
	model: string;
	description?: string;
	capabilities: string[];
	/** Context size reported by the provider's model listing, when it reports one. */
	contextLength?: number;
	/** Draft sidecars downloaded alongside the model, e.g. `mtp` or `dflash`. */
	draftSidecars?: ModelSidecarBadge[];
	modalities?: ModelModalities;
	details?: ApiModelDetails['details'];
	meta?: ApiModelDataEntry['meta'];
	parsedId?: ParsedModelId;
	aliases?: string[];
	tags?: string[];
}

/** UI-only load progress for one model, driven by the /models/sse feed. */
export interface ModelLoadProgress {
	stages: ApiModelLoadStage[];
	current: ApiModelLoadStage;
	value: number;
}

/** Per-file bytes of an in-flight download. */
export interface ModelDownloadFileProgress {
	done: number;
	total: number;
}

/** Progress of an in-flight download, summed across its files. */
export interface ModelDownloadFilesProgress extends LlamaUiModelDownloadProgress {
	/** Per-file progress keyed by file URL. */
	files: Record<string, ModelDownloadFileProgress>;
}

/** One tracked download of the status feed, in flight or paused. */
export interface ModelDownloadEntry {
	isPaused: boolean;
	progress: ModelDownloadFilesProgress | null;
	repoWithTag: string;
}

export interface ParsedModelId {
	raw: string;
	orgName: string | null;
	modelName: string | null;
	params: string | null;
	activatedParams: string | null;
	quantization: string | null;
	sidecar: ModelSidecar | null;
	tags: string[];
}

/** Draft sidecar of a model, shown as a `+ [KIND] [QUANT]` badge pair. */
export interface ModelSidecarBadge {
	kind: ModelSidecar;
	/** Quantization of the sidecar file itself; null when the name carries none. */
	quant: string | null;
	/** Repo the sidecar file belongs to, which may differ from the model's. */
	repo: string;
	/** True while the draft is still coming down; a download row reads it as in flight. */
	pending?: boolean;
}

/** Modality capabilities for file validation. */
export interface ModalityCapabilities {
	hasVision: boolean;
	hasAudio: boolean;
	hasVideo: boolean;
}

/**
 * How one row of the model selector's list is dressed, which depends on the group it stands in: a
 * model with its family beside it borrows the family heading's avatar and needs no org name twice,
 * while a model standing alone wears its base org's avatar and keeps whatever the setting allows.
 */
export interface ModelRowDress {
	/** The base organization's avatar, for a row no family heading stands over. */
	baseOrgAvatar: boolean;
	/** Leave the organization's name out of the model's id. */
	hideOrgName: boolean;
	/** The model's only file: the row says the model itself, there being no line above it. */
	standalone?: boolean;
}

/** Sidecar file a listing reports as its own model entry, paired back to its model. */
export interface ModelSidecarFile {
	id: string;
	kind: ModelSidecar;
	/** Repo the sidecar belongs to, e.g. `ggml-org/Qwen3.6-35B-A3B-GGUF`. */
	model: string;
	/** Parameter count the sidecar reports, e.g. `35B-A3B`. */
	params: string | null;
	/** Quantization of the sidecar file, e.g. `Q4_0`. */
	quant: string | null;
}

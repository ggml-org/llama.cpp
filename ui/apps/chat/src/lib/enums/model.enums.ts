export { ModelCapability, ModelDraftSidecar, ModelModality } from '@ggml-org/llama-ui/models';

/** How the model selector names a model. */
export enum ModelNameStyle {
	/** Organization, quantization and draft badges, tags and aliases too. */
	DETAILED = 'detailed',
	/** The full identifier, as llama-server lists it. */
	RAW = 'raw',
	/** The model's name, its parameters, quantization and drafts in the list. */
	SHORT = 'short'
}

/**
 * Non-draft sidecar file types. A sidecar is any auxiliary GGUF file
 * accompanying the main model weights.
 */
export enum ModelAuxSidecar {
	/** Importance-matrix data used to build imatrix quants; not loaded at serve time. */
	IMATRIX = 'imatrix',
	/** Multimodal projector: unlocks vision and/or audio input modalities. */
	MMPROJ = 'mmproj'
}

/**
 * Role of a selectable GGUF in the download options: the main weights, a
 * speculative-decoding draft sidecar, or an auxiliary sidecar (mmproj).
 */
export enum ModelSelectableFileKind {
	AUX = 'aux',
	DRAFT = 'draft',
	MAIN = 'main'
}

/**
 * Why an in-flight download is being stopped, so the terminal `download_failed` feed
 * event can be attributed: a user pause (resumable) or a user cancel (discard).
 */
export enum ModelDownloadStopRequest {
	CANCEL = 'cancel',
	PAUSE = 'pause'
}

/**
 * Destructive download action the user is asked to confirm: stop and discard an
 * in-flight download, or delete an already-downloaded model from disk. Both
 * resolve through the same store removal call, differing only in the copy.
 */
export enum ModelDownloadConfirmAction {
	CANCEL = 'cancel',
	DELETE = 'delete'
}

/** What a table row group folds: the quants of one repo, or its variants. */
export enum ModelGroupKind {
	QUANTS = 'quants',
	VARIANTS = 'variants'
}

/** Kind of one collapsible block of the models manager table. */
export enum ModelsTableGroupKind {
	DOWNLOADING = 'downloading',
	FAVORITES = 'favorites',
	HIDDEN = 'hidden',
	LOADED = 'loaded',
	LOCAL = 'local'
}

/** Download state a manager row reports in place of its load state. */
export enum ModelRowDownloadState {
	DOWNLOADED = 'downloaded',
	DOWNLOADING = 'downloading',
	PAUSED = 'paused'
}

/** Column the models manager table can be ordered by. */
export enum ModelsTableSortKey {
	CONTEXT = 'context',
	NAME = 'name'
}

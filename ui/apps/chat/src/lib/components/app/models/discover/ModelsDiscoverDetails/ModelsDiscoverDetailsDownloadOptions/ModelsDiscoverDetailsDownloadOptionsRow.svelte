<script lang="ts">
	import ModelsDiscoverDetailsDownloadOptionsDownloadCommand from './ModelsDiscoverDetailsDownloadOptionsDownloadCommand.svelte';
	import ModelsDiscoverDetailsDownloadOptionsDraftDownloadButton from './ModelsDiscoverDetailsDownloadOptionsDraftDownloadButton.svelte';
	import ModelsDiscoverDetailsDownloadOptionsQuantDownloadButton from './ModelsDiscoverDetailsDownloadOptionsQuantDownloadButton.svelte';
	import { ModelQuantRow } from '@ggml-org/llama-ui/models';
	import type { ModelDraftSidecar } from '#lib/enums/index.ts';
	import type { ModelQuantChip } from '#lib/types/index.ts';
	import { minMemoryTierGb } from '#lib/utils/index.ts';

	interface Props {
		/** Bit depth of the row; `99` renders as "Other". */
		bitDepth: number;
		/** The row's main quant chips. */
		files: ModelQuantChip[];
		/** Full HuggingFace repo id, for the row's command preview. */
		modelId: string;
		/** Draft kind the panel pulls with the model, null when the sidecars are off. */
		draftKind?: ModelDraftSidecar | null;
		/** Draft kinds the repo ships, for the command's own pick. */
		draftKinds?: ModelDraftSidecar[];
		/** Forwarded to the command: the panel follows its draft pick. */
		onDraftKindChange?: (kind: ModelDraftSidecar) => void;
		/** Forwarded to each chip: ask the parent to confirm a cancel. */
		onRequestCancel?: (repoWithTag: string) => void;
		/** Forwarded to each chip: ask the parent to confirm a delete. */
		onRequestDelete?: (repoWithTag: string) => void;
	}

	let {
		bitDepth,
		draftKind = null,
		draftKinds = [],
		files,
		modelId,
		onDraftKindChange,
		onRequestCancel,
		onRequestDelete
	}: Props = $props();

	let mainFile = $derived(files[0] ?? null);
	let mainMemGb = $derived(mainFile ? minMemoryTierGb(mainFile.size ?? 0) : null);
	// the row's weights plus, when one rides along, the draft's own tier
	let totalMemGb = $derived.by(() => {
		if (mainMemGb === null) return null;

		const draftGb = mainFile?.companion?.size ? minMemoryTierGb(mainFile.companion.size) : 0;

		return mainMemGb + (draftGb ?? 0);
	});

	/** Drafts a downloaded quant is missing, each getting a chip of its own to add. */
	let missingDrafts = $derived(
		files.flatMap((file) =>
			file.state.isDownloaded && file.companion && !file.companion.onDisk
				? [{ companion: file.companion, repoWithTag: file.state.repoWithTag }]
				: []
		)
	);
</script>

<ModelQuantRow {bitDepth} memGb={totalMemGb}>
	{#each files as file (file.path)}
		<ModelsDiscoverDetailsDownloadOptionsQuantDownloadButton
			{file}
			{onRequestCancel}
			{onRequestDelete}
		/>
	{/each}

	{#each missingDrafts as draft (draft.repoWithTag + ':' + draft.companion.kind)}
		<ModelsDiscoverDetailsDownloadOptionsDraftDownloadButton
			companion={draft.companion}
			repoWithTag={draft.repoWithTag}
		/>
	{/each}

	{#snippet command()}
		<ModelsDiscoverDetailsDownloadOptionsDownloadCommand
			{draftKind}
			{draftKinds}
			{modelId}
			{onDraftKindChange}
			quant={mainFile?.quant ?? null}
		/>
	{/snippet}
</ModelQuantRow>

<script lang="ts">
	import { labelFor } from './download-options.utils';
	import { ModelQuantChip as ModelQuantChipView } from '@ggml-org/llama-ui/models';
	import { modelsStore } from '#lib/stores/index.ts';
	import type { ModelQuantChip } from '#lib/types/index.ts';
	import type { ComponentProps } from 'svelte';

	interface Props {
		/** The main quant chip: its file, its download state and its joined drafts. */
		file: ModelQuantChip;
		/** Ask the parent to confirm deleting a downloaded model; the chip owns no dialog. */
		onRequestDelete?: (repoWithTag: string) => void;
		/** Ask the parent to confirm cancelling an in-flight download. */
		onRequestCancel?: (repoWithTag: string) => void;
	}

	let { file, onRequestCancel, onRequestDelete }: Props = $props();

	let entry = $derived(file.state);

	let state = $derived<NonNullable<ComponentProps<typeof ModelQuantChipView>['state']>>(
		entry.isDownloaded
			? 'downloaded'
			: entry.isDownloading
				? 'downloading'
				: entry.isPaused
					? 'paused'
					: entry.isFailed
						? 'failed'
						: 'idle'
	);

	let companion = $derived(
		file.companion
			? {
					kind: file.companion.kind,
					onDisk: file.companion.onDisk,
					quant: file.companion.quant ?? undefined,
					sizeBytes: file.companion.size
				}
			: null
	);

	/** Queue the download; a failed attempt leaves partial files, drop them first. */
	async function startDownload() {
		try {
			if (entry.isFailed) await modelsStore.status.cancelDownload(entry.repoWithTag);

			// the joined drafts and the mmproj ride along: the server picks their files
			await modelsStore.status.downloadModel(entry.repoWithTag, file.sidecars);
		} catch {
			// the store already toasted the failure
		}
	}
</script>

<ModelQuantChipView
	{companion}
	label={labelFor(file.path)}
	onCancel={() => onRequestCancel?.(entry.repoWithTag)}
	onDelete={() => onRequestDelete?.(entry.repoWithTag)}
	onDownload={() => void startDownload()}
	onPause={() => void modelsStore.status.pauseDownload(entry.repoWithTag)}
	onResume={() => void modelsStore.status.downloadModel(entry.repoWithTag).catch(() => {})}
	progress={entry.progress}
	sizeBytes={file.size ?? 0}
	{state}
/>

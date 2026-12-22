<script lang="ts">
	import { cn } from '../../ui/utils.js';

	interface Props {
		label: string;
		value: string;
		/** Sets the value in the mono face, for an address, a path or an id. */
		mono?: boolean;
		class?: string;
	}

	let { class: className, label, mono = false, value }: Props = $props();
</script>

<!-- a label | value pair, as the Hugging Face model page lists a model's metadata, on the
     raised surface of the tertiary button. A long value is cut and shows in full on hover -->
<span
	class={cn(
		'inline-flex max-w-full min-w-0 items-center divide-x divide-border rounded-md bg-muted/60 text-caption elevated-control dark:bg-muted/75',
		className
	)}
	data-slot="metadata-chip"
>
	<span class="shrink-0 px-2.5 py-1 text-muted-foreground">{label}</span>

	<span class={cn('min-w-0 truncate px-2.5 py-1 font-medium', mono && 'font-mono')} title={value}>
		{value}
	</span>
</span>

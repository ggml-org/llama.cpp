<script lang="ts">
	import { SIDEBAR_ROW_HOVER_CLASS } from '#lib/constants/index.ts';

	interface Props {
		expanded: boolean;
		onToggle: () => void;
	}

	let { expanded, onToggle }: Props = $props();
</script>

<!-- sits after the section's last row, sized like one but lighter than the
     section's heading: "Show more" opens the
     whole section, "Show less" closes it back to its first rows -->
<button
	class="flex min-h-9 w-full cursor-pointer items-center rounded-lg px-2 py-1.5 text-left text-body-sm font-normal text-muted-foreground max-md:min-h-12 max-md:rounded-2xl max-md:px-3.5 max-md:text-body md:min-h-8 md:px-(--sidebar-row-padding) transition-colors hover:text-foreground {SIDEBAR_ROW_HOVER_CLASS}"
	onclick={onToggle}
	type="button"
>
	{expanded ? 'Show less' : 'Show more'}
</button>

<script lang="ts">
	import { toolsStore } from '#lib/stores/index.ts';
	import {
		getMentionBadgeIconPaths,
		getMentionBadgeTitle,
		MENTION_BADGE_CLASSNAME,
		MENTION_BADGE_ICON_CLASSNAME,
		MENTION_BADGE_SVG_ATTRIBUTES
	} from '#lib/utils/index.ts';

	interface Props {
		name: string;
		path: string;
	}

	let { name, path }: Props = $props();

	let title = $derived(getMentionBadgeTitle(path, toolsStore.serverHome));
</script>

<!-- The chip is a flex container, so template whitespace between its
     children collapses away and the icon keeps its `gap-1` spacing. -->
<span class={MENTION_BADGE_CLASSNAME} {title}>
	<svg {...MENTION_BADGE_SVG_ATTRIBUTES} class={MENTION_BADGE_ICON_CLASSNAME}>
		{#each getMentionBadgeIconPaths(path) as d (d)}
			<path {d} />
		{/each}
	</svg>

	<span class="shrink-0 truncate">{name}</span>
</span>

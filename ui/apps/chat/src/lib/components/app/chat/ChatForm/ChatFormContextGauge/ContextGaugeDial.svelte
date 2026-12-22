<script lang="ts">
	import { colorLevelTextClass } from './context-gauge';
	import { CONTEXT_GAUGE_DIAL_SIZES } from '#lib/constants/index.ts';
	import type { ColorLevel } from '#lib/enums/index.ts';

	interface Props {
		percent: number | null;
		level: ColorLevel;
		/** sm inline, md a phone's inline touch target, key the icon of a phone's corner key */
		size?: keyof typeof CONTEXT_GAUGE_DIAL_SIZES;
		/** The model is loading: a short arc runs round the track, the dial's own size and stroke. */
		loading?: boolean;
	}

	/** How much of the track the loading arc covers. */
	const LOADING_ARC_FRACTION = 0.25;

	let { level, loading = false, percent, size = 'sm' }: Props = $props();

	const dial = $derived(CONTEXT_GAUGE_DIAL_SIZES[size]);
	const center = $derived(dial.grid / 2);
	const circumference = $derived(2 * Math.PI * dial.radius);

	// one reading everywhere: the information colour at rest, then the warning and the danger
	const strokeLevelClass = $derived(colorLevelTextClass(level));
</script>

<svg
	class={[dial.sizeClass, loading && 'animate-spin text-muted-foreground']}
	fill="none"
	viewBox="0 0 {dial.grid} {dial.grid}"
>
	<circle
		cx={center}
		cy={center}
		r={dial.radius}
		stroke="currentColor"
		stroke-opacity={dial.trackOpacity}
		stroke-width={dial.strokeWidth}
	/>

	<circle
		class={loading ? undefined : `transition-colors duration-300 ${strokeLevelClass}`}
		cx={center}
		cy={center}
		r={dial.radius}
		stroke="currentColor"
		stroke-dasharray={circumference}
		stroke-dashoffset={loading
			? circumference * (1 - LOADING_ARC_FRACTION)
			: percent !== null
				? circumference * (1 - percent / 100)
				: circumference}
		stroke-linecap="round"
		stroke-width={dial.strokeWidth}
		transform="rotate(-90 {center} {center})"
	/>
</svg>

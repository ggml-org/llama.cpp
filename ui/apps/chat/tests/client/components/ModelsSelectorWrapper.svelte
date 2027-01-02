<script lang="ts">
	import * as Tooltip from '@ggml-org/llama-ui/ui/tooltip';
	import ModelsSelector from '#lib/components/app/models/ModelsSelector/ModelsSelector.svelte';
</script>

<Tooltip.Provider>
	<ModelsSelector />
</Tooltip.Provider>

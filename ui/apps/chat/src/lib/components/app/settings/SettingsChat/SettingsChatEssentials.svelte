<!--
	The few settings most people change, as rows: a choice as a toggle group and a switch at the
	row's end, a text under its label. Changes apply as they are made, as every other field's.
-->
<script lang="ts">
	import SettingsFieldRevert from './SettingsFieldRevert.svelte';
	import { Label } from '@ggml-org/llama-ui/ui/label';
	import { Switch } from '@ggml-org/llama-ui/ui/switch';
	import { Textarea } from '@ggml-org/llama-ui/ui/textarea';
	import * as ToggleGroup from '@ggml-org/llama-ui/ui/toggle-group';
	import { ICON_CLASS_DEFAULT, SETTINGS_KEYS } from '#lib/constants/index.ts';
	import { SettingsFieldType } from '#lib/enums/settings.enums.ts';
	import { useSettingsFieldDefaults } from '#lib/hooks/use-settings-field-defaults.svelte.ts';

	interface Props {
		fields: SettingsFieldConfig[];
		localConfig: SettingsConfigType;
		onConfigChange: (key: string, value: string | boolean) => void;
		onThemeChange?: (theme: string) => void;
	}

	let { fields, localConfig, onConfigChange, onThemeChange }: Props = $props();

	const fieldDefaults = useSettingsFieldDefaults(() => localConfig);

	// typed text is handed on once the field is left, as in the other fields, so the Revert puts
	// back the text from before the edit rather than from before its last keystroke
	function handleTextChange(event: Event & { currentTarget: HTMLTextAreaElement }) {
		const input = event.currentTarget;
		const key = input.name;

		if (input.value === String(localConfig[key] ?? '')) return;

		onConfigChange(key, input.value);
		input.value = String(localConfig[key] ?? '');
	}

	function handleChoice(key: string, value: string) {
		// a toggle group lets its pressed key be released; a setting keeps its value
		if (!value) return;

		if (key === SETTINGS_KEYS.THEME && onThemeChange) onThemeChange(value);
		else onConfigChange(key, value);
	}
</script>

<!-- min-h-9.5: a row without a description is as tall as one with a description -->
<div class="flex flex-col gap-5">
	{#each fields as field (field.key)}
		{#if field.type === SettingsFieldType.SELECT}
			<div class="flex min-h-9.5 items-center justify-between gap-6">
				<Label class="text-label" for={field.key}>{field.label}</Label>

				<div class="flex items-center gap-2">
					<SettingsFieldRevert fieldKey={field.key} />

					<ToggleGroup.Root
						class="w-fit"
						id={field.key}
						onValueChange={(value) => handleChoice(field.key, value)}
						type="single"
						value={String(localConfig[field.key] ?? '')}
					>
						{#each field.options ?? [] as option (option.value)}
							<ToggleGroup.Item aria-label={option.label} title={option.label} value={option.value}>
								{#if option.icon}
									<option.icon class={ICON_CLASS_DEFAULT} />
								{:else}
									{option.label}
								{/if}
							</ToggleGroup.Item>
						{/each}
					</ToggleGroup.Root>
				</div>
			</div>
		{:else if field.type === SettingsFieldType.CHECKBOX}
			<div class="flex min-h-9.5 items-center justify-between gap-12">
				<div class="grid gap-0.5">
					<Label class="text-label" for={field.key}>{field.label}</Label>

					{#if fieldDefaults.helpOf(field)}
						<p class="text-caption text-muted-foreground">{fieldDefaults.helpOf(field)}</p>
					{/if}
				</div>

				<Switch
					checked={fieldDefaults.isForcedOn(field) || Boolean(localConfig[field.key])}
					disabled={fieldDefaults.isLocked(field)}
					id={field.key}
					onCheckedChange={(checked) => onConfigChange(field.key, checked)}
					size="md"
				/>
			</div>
		{:else if field.type === SettingsFieldType.TEXTAREA}
			<div class="grid gap-2">
				<div class="flex items-start justify-between gap-4">
					<div class="grid gap-0.5">
						<Label class="text-label" for={field.key}>{field.label}</Label>

						{#if field.help}
							<p class="text-caption text-muted-foreground">{field.help}</p>
						{/if}
					</div>

					<SettingsFieldRevert fieldKey={field.key} />
				</div>

				<Textarea
					class="min-h-18 w-full"
					id={field.key}
					name={field.key}
					onblur={handleTextChange}
					onchange={handleTextChange}
					placeholder={field.placeholder ?? ''}
					value={String(localConfig[field.key] ?? '')}
				/>
			</div>
		{/if}
	{/each}
</div>

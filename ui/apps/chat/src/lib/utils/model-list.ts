import { ModelModality } from '#lib/enums/index.ts';
import type { ModelOption, ModelSidecarBadge } from '#lib/types/models.js';
import { nameOf, repoOf } from '#lib/utils/model-names.ts';
import { isAuxSidecar } from '#lib/utils/sidecars.ts';

/** Model list helpers: search, grouping and windowing of the selector rows. */

export interface ModelItem {
	option: ModelOption;
}

/** The label a file's row wears: its quant, or the repo's name when its id carries none. */
export function quantOf(option: ModelOption): string {
	return option.parsedId?.quantization ?? nameOf(repoOf(option.model));
}

/** The draft sidecars worth badging on a row, the auxiliary ones left out. */
export function badgedDraftSidecars(option: ModelOption): ModelSidecarBadge[] {
	return option.draftSidecars?.filter((badge) => !isAuxSidecar(badge.kind)) ?? [];
}

/** One model of the selector's list, with every file of it the section lists. */
export interface ModelItemGroup {
	/** The line the files hang under: the first of them, as the listing gives them. */
	base: ModelItem;
	/** Every file of the model, in the order the listing gives them. */
	items: ModelItem[];
	key: string;
}

/**
 * Gather a section's rows by the model they belong to, so a model shows as one line with its files
 * under it rather than a line per file. A family keeps the place its first file has in the list.
 */
export function modelItemGroups(items: ModelItem[]): ModelItemGroup[] {
	const byRepo = new Map<string, ModelItemGroup>();

	for (const item of items) {
		const key = repoOf(item.option.model);
		const group = byRepo.get(key);

		if (group) group.items.push(item);
		else byRepo.set(key, { base: item, items: [item], key });
	}

	return [...byRepo.values()];
}

export interface OrgGroup {
	orgName: string | null;
	items: ModelItem[];
}

export interface GroupedModelOptions {
	available: OrgGroup[];
}

function matchesModality(option: ModelOption, term: string): boolean {
	const modalities = option.modalities;

	if (!modalities) return false;

	switch (term) {
		case ModelModality.VISION.toLowerCase():
			return modalities.vision;
		case ModelModality.AUDIO.toLowerCase():
			return modalities.audio;
		case ModelModality.VIDEO.toLowerCase():
			return modalities.video;
		default:
			return false;
	}
}

export function filterModelOptions(options: ModelOption[], searchTerm: string): ModelOption[] {
	const term = searchTerm.trim().toLowerCase();

	if (!term) return options;

	return options.filter(
		(option) =>
			option.model.toLowerCase().includes(term) ||
			option.name?.toLowerCase().includes(term) ||
			option.aliases?.some((alias: string) => alias.toLowerCase().includes(term)) ||
			option.tags?.some((tag: string) => tag.toLowerCase().includes(term)) ||
			matchesModality(option, term)
	);
}

/**
 * The few models a phone's picker opens with: the chat's model, the one that transcribes
 * dictation, the loaded ones, then favorites, then the recently picked, each once and in that
 * order, up to `limit`. The active and recent ids are option ids, the dictation model's a model, and the
 * favorites are repos: a heart belongs to the model rather than to the quant it was pressed on, so a
 * favorited model brings every quant of it that is listed.
 */
export function pickQuickModels(input: {
	activeId?: string | null;
	dictationModel?: string | null;
	/** The repos the conversation's favorites cover. */
	favoriteIds: Set<string>;
	limit: number;
	loadedIds: Set<string>;
	options: ModelOption[];
	recentIds: string[];
}): ModelItem[] {
	const { activeId, dictationModel, favoriteIds, limit, loadedIds, options, recentIds } = input;
	const picked: ModelOption[] = [];
	const add = (option: ModelOption | undefined) => {
		if (option && picked.length < limit && !picked.includes(option)) picked.push(option);
	};

	add(options.find((option) => option.id === activeId));
	add(options.find((option) => option.model === dictationModel));

	for (const option of options) if (loadedIds.has(option.id)) add(option);
	for (const option of options) if (favoriteIds.has(repoOf(option.model))) add(option);
	for (const id of recentIds) add(options.find((option) => option.id === id));

	return picked.map((option) => ({ option }));
}

/**
 * The options gathered by the model they belong to - their repo, the id less its quant - in the
 * order the list gives them. The selector's sections are models rather than files: one of these
 * groups is placed once, so its quants never split between the sections.
 */
export function optionsByRepo(options: ModelOption[]): Map<string, ModelOption[]> {
	const byRepo = new Map<string, ModelOption[]>();

	for (const option of options) {
		const repo = repoOf(option.model);
		const quants = byRepo.get(repo);

		if (quants) quants.push(option);
		else byRepo.set(repo, [option]);
	}

	return byRepo;
}

/**
 * Cut the local groups down to a window of rows, so the caller can grow it as
 * the list scrolls.
 */
export function windowLocalGroups(
	groups: GroupedModelOptions,
	limit: number
): { available: OrgGroup[]; shown: number } {
	let budget = limit;

	const available: OrgGroup[] = [];

	let shown = 0;

	for (const group of groups.available) {
		if (budget <= 0) break;

		const items = group.items.slice(0, budget);

		budget -= items.length;
		shown += items.length;

		if (items.length > 0) available.push({ ...group, items });
	}

	return { available, shown };
}

export function groupModelOptions(filteredOptions: ModelOption[]): GroupedModelOptions {
	const available: OrgGroup[] = [];
	const orgGroups = new Map<string, ModelItem[]>();

	for (const option of filteredOptions) {
		const key = option.parsedId?.orgName ?? '';

		if (!orgGroups.has(key)) orgGroups.set(key, []);

		orgGroups.get(key)!.push({ option });
	}

	for (const [orgName, items] of orgGroups) {
		// The org-less group has no header, so it goes first to not read as part of the org above it
		if (orgName) available.push({ items, orgName });
		else available.unshift({ items, orgName: null });
	}

	return { available };
}

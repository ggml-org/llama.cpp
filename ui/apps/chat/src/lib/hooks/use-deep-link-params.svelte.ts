import { URL_PARAMS } from '#lib/constants/index.ts';
import { modelsStore, serverStore, uiStore } from '#lib/stores/index.ts';
import { goto } from '#lib/utils/navigation.ts';
import { page } from '$app/state';
import { SvelteURL } from 'svelte/reactivity';

/** The value of `?load=` that starts loading the picked model in router mode. */
const LOAD_PARAM_ENABLED = 'true';

/**
 * The `?model=`, `?q=` and `?load=` deep links of the start page and a chat: picks the model, shows
 * the "model not available" dialog when it can't be picked, and clears the params once handled so
 * a refresh does not replay them. What `?q=` does differs per route, so the route passes it in.
 *
 * @param onQuery Called with the `?q=` prompt once the model is settled.
 */
export function useDeepLinkParams(onQuery: (query: string) => Promise<void>) {
	let showModelNotAvailable = $state(false);
	let requestedModelName = $state('');

	const queryParam = $derived(page.url.searchParams.get(URL_PARAMS.QUERY));
	const modelParam = $derived(page.url.searchParams.get(URL_PARAMS.MODEL));
	const loadParam = $derived(page.url.searchParams.get(URL_PARAMS.LOAD));
	const availableModelNames = $derived(modelsStore.models.map((m) => m.model));

	function clearUrlParams() {
		const url = new SvelteURL(page.url.href);

		url.searchParams.delete(URL_PARAMS.QUERY);
		url.searchParams.delete(URL_PARAMS.MODEL);
		url.searchParams.delete(URL_PARAMS.LOAD);

		goto(url.toString(), { replace: true, shallow: true });
	}

	function reportModelNotAvailable(name: string) {
		uiStore.deepLinkPrompt = null;
		clearUrlParams();
		requestedModelName = name;
		showModelNotAvailable = true;
	}

	/** Selects the requested model, then runs `?q=`; stops at the dialog when the model fails. */
	async function handle() {
		try {
			await settleModelAndQuery();
		} catch (error) {
			// the prompt is not sent: drop it so the page shows the new-chat screen again
			uiStore.deepLinkPrompt = null;

			throw error;
		}
	}

	async function settleModelAndQuery() {
		await modelsStore.fetch();

		if (modelParam) {
			const model = modelsStore.findModelByName(modelParam);

			if (!model) return reportModelNotAvailable(modelParam);

			try {
				await modelsStore.selectModelById(model.id);

				// with ?load=true in router mode, start loading right away so the model is
				// ready sooner; not awaited so the UI stays usable
				if (
					loadParam === LOAD_PARAM_ENABLED &&
					serverStore.isRouterMode &&
					!modelsStore.isModelLoaded(model.id)
				) {
					modelsStore.status
						.load(model.id)
						.catch((error) => console.error('Failed to load model:', error));
				}
			} catch (error) {
				console.error('Failed to select model:', error);

				return reportModelNotAvailable(modelParam);
			}
		}

		if (queryParam !== null) {
			await onQuery(queryParam);
			clearUrlParams();
		} else {
			uiStore.deepLinkPrompt = null;

			if (modelParam) clearUrlParams();
		}
	}

	return {
		get availableModelNames() {
			return availableModelNames;
		},
		handle,
		get hasParams() {
			return queryParam !== null || modelParam !== null;
		},
		get requestedModelName() {
			return requestedModelName;
		},
		get showModelNotAvailable() {
			return showModelNotAvailable;
		},
		set showModelNotAvailable(value: boolean) {
			showModelNotAvailable = value;
		}
	};
}

/**
 * serverStore - Server connection state, configuration and role detection
 *
 * Owns the connection state and properties fetched from /props, plus MODEL
 * vs ROUTER role detection and server-wide generation defaults. Uses
 * PropsService for the /props fetch.
 */

import { HTTP_STATUS } from '#lib/constants/index.ts';
import { ServerRole } from '#lib/enums/index.ts';
import { PropsService } from '#lib/services/props.service.ts';
import { ApiError } from '#lib/utils/index.ts';

const LOADING_RETRY_INTERVAL_MS = 1000;
/** How long a server that doesn't answer is retried quietly before the UI says it's unavailable. */
const SERVER_CONNECT_GRACE_MS = 3000;

class ServerStore {
	/** Whether llama-server turns away a request without an API key (`--api-key`); null until checked. */
	asksForApiKey = $state<boolean | null>(null);
	error = $state<string | null>(null);
	/** In the first seconds of connecting, while the server doesn't answer yet: the UI shows a quiet loading state, not an error. */
	isConnecting = $state(false);
	loading = $state(false);
	props = $state<ApiLlamaCppServerProps | null>(null);
	role = $state<ServerRole | null>(null);
	status = $state<number | null>(null);
	private fetchPromise: Promise<void> | null = null;
	private graceTimer: ReturnType<typeof setTimeout> | null = null;
	private hasHadGrace = false;
	private retryTimer: ReturnType<typeof setTimeout> | null = null;

	get contextSize(): number | null {
		const nCtx = this.props?.default_generation_settings?.n_ctx;

		return typeof nCtx === 'number' ? nCtx : null;
	}

	get defaultParams(): ApiLlamaCppServerProps['default_generation_settings']['params'] | null {
		return this.props?.default_generation_settings?.params || null;
	}

	get isModelMode(): boolean {
		return this.role === ServerRole.MODEL;
	}

	get isRouterMode(): boolean {
		return this.role === ServerRole.ROUTER;
	}

	get uiSettings(): Record<string, string | number | boolean> | undefined {
		return this.props?.ui_settings ?? this.props?.webui_settings;
	}

	clear(): void {
		this.clearRetryTimer();
		this.endGrace();
		this.hasHadGrace = false;
		this.props = null;
		this.error = null;
		this.status = null;
		this.loading = false;
		this.role = null;
		this.fetchPromise = null;
	}

	/**
	 * @param background - Set by the automatic retry poll: skips the `loading` flag, so the alert's Retry button doesn't spin on every tick.
	 */
	async fetch({ background = false }: { background?: boolean } = {}): Promise<void> {
		if (this.fetchPromise) return this.fetchPromise;

		this.clearRetryTimer();

		if (!background) {
			this.loading = true;
		}

		if (this.props === null) this.startGrace();

		const fetchPromise = (async () => {
			try {
				const props = await PropsService.fetch();

				this.props = props;
				this.error = null;
				this.status = null;
				this.endGrace();
				this.detectRole(props);
			} catch (error: unknown) {
				this.error = error instanceof Error ? error.message : String(error);
				this.status = error instanceof ApiError ? error.status : null;
				console.error('Error fetching server properties:', error);

				// no answer at all (apiFetch wraps fetch's TypeError) may be a server still starting
				const isUnreachable = error instanceof Error && error.cause instanceof TypeError;

				if (!isUnreachable) this.endGrace();

				if (isUnreachable || this.status === HTTP_STATUS.SERVICE_UNAVAILABLE) {
					this.scheduleRetry();
				}
			} finally {
				if (!background) {
					this.loading = false;
				}

				this.fetchPromise = null;
			}
		})();

		this.fetchPromise = fetchPromise;
		await fetchPromise;
	}

	private clearRetryTimer(): void {
		if (this.retryTimer) {
			clearTimeout(this.retryTimer);
			this.retryTimer = null;
		}
	}

	private detectRole(props: ApiLlamaCppServerProps): void {
		const newRole = props?.role === ServerRole.ROUTER ? ServerRole.ROUTER : ServerRole.MODEL;

		if (this.role !== newRole) {
			this.role = newRole;
			console.info(`Server running in ${newRole === ServerRole.ROUTER ? 'ROUTER' : 'MODEL'} mode`);
		}
	}

	private endGrace(): void {
		if (this.graceTimer) {
			clearTimeout(this.graceTimer);
			this.graceTimer = null;
		}

		this.isConnecting = false;
	}

	private scheduleRetry(): void {
		if (this.retryTimer) return;

		this.retryTimer = setTimeout(() => {
			this.retryTimer = null;
			this.fetch({ background: true });
		}, LOADING_RETRY_INTERVAL_MS);
	}

	private startGrace(): void {
		if (this.hasHadGrace) return;

		this.hasHadGrace = true;
		this.isConnecting = true;
		this.graceTimer = setTimeout(() => this.endGrace(), SERVER_CONNECT_GRACE_MS);
	}
}

export const serverStore = new ServerStore();

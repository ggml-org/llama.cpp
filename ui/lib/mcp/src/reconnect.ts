import { MCP_RECONNECT } from './constants.js';

interface ReconnectOptions {
	/** Checked after each wait: true ends the retries, and the call resolves with undefined. */
	cancelled: () => boolean;
	/** Told of each failed or timed-out attempt, before the next wait. */
	onFailure?: (error: unknown) => void;
}

/**
 * Retry `attempt` with the MCP_RECONNECT backoff until it succeeds or the caller cancels.
 * Waits before every attempt, and gives each one ATTEMPT_TIMEOUT_MS to finish.
 */
export async function reconnectWithBackoff<T>(
	attempt: () => Promise<T>,
	{ cancelled, onFailure }: ReconnectOptions
): Promise<T | undefined> {
	for (let delay = MCP_RECONNECT.INITIAL_DELAY; ; ) {
		await new Promise((resolve) => setTimeout(resolve, delay));

		if (cancelled()) return undefined;

		let timer: ReturnType<typeof setTimeout> | undefined;

		try {
			const timeout = new Promise<never>((_, reject) => {
				timer = setTimeout(
					() =>
						reject(
							new Error(`Reconnect attempt timed out after ${MCP_RECONNECT.ATTEMPT_TIMEOUT_MS}ms`)
						),
					MCP_RECONNECT.ATTEMPT_TIMEOUT_MS
				);
			});

			return await Promise.race([attempt(), timeout]);
		} catch (error) {
			onFailure?.(error);
			delay = Math.min(delay * MCP_RECONNECT.BACKOFF_MULTIPLIER, MCP_RECONNECT.MAX_DELAY);
		} finally {
			clearTimeout(timer);
		}
	}
}

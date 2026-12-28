export interface NormalizedError {
  message: string;
}

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === 'object' && value !== null && !Array.isArray(value)
}

function getResponseMessage(error: unknown): string | null {
  if (!isRecord(error) || !isRecord(error.response) || !isRecord(error.response.data)) return null
  const message = error.response.data.message
  return typeof message === 'string' && message.trim() ? message : null
}

export function normalizeError(error: unknown): NormalizedError {
  const responseMessage = getResponseMessage(error)
  if (responseMessage) return { message: responseMessage }
  if (error instanceof Error) return { message: error.message || error.name }
  if (typeof error === 'string' && error.length > 0) return { message: error }
  if (isRecord(error) && typeof error.message === 'string' && error.message.trim()) {
    return { message: error.message }
  }
  return { message: 'Unexpected error' }
}

export function getErrorMessage(error: unknown, fallback: string): string {
  const message = normalizeError(error).message
  return message === 'Unexpected error' ? fallback : message
}

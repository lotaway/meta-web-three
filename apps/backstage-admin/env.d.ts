/// <reference types="vite/client" />
interface ImportMetaEnv {
  readonly VITE_BASE_SERVER_URL?: string
  readonly VITE_API_DOC_HOST?: string
  readonly VITE_UPLOAD_URL?: string
  readonly VITE_BLOCKCHAIN_ENABLED?: string
  readonly VITE_WS_HOST?: string
  readonly VITE_WS_PORT?: string
}
interface ImportMeta {
  readonly env: ImportMetaEnv
}

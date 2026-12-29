import http from '@/utils/http'

export interface Wallet {
  id: number
  userId: string
  chainType: 'ETHEREUM' | 'POLYGON' | 'BSC' | 'SOLANA' | 'POLKADOT'
  address: string
  balance: number
  status: 'ACTIVE' | 'FROZEN' | 'CLOSED'
  createdAt: string
  updatedAt?: string
}

export interface WalletTransaction {
  id: number
  walletId: number
  userId: string
  operatorId: string
  type: 'DEPOSIT' | 'WITHDRAW'
  amount: number
  balanceBefore: number
  balanceAfter: number
  createdAt: string
}

export interface WalletTransactionListResponse {
  list: WalletTransaction[]
  total: number
  pageNum: number
  pageSize: number
}

export interface WalletQueryParam {
  pageNum?: number
  pageSize?: number
  userId?: string
  chainType?: string
  status?: string
}

export interface WalletListResponse {
  list: Wallet[]
  total: number
  pageNum: number
  pageSize: number
}

export function createWalletAPI(data: { userId: string; chainType: string; address: string }) {
  return http<Wallet>({ url: '/api/admin/wallet', method: 'post', data })
}

export function getWalletByIdAPI(id: number) {
  return http<Wallet>({ url: `/api/admin/wallet/${id}`, method: 'get' })
}

export function getWalletsAPI(params?: WalletQueryParam) {
  return http<WalletListResponse>({ url: '/api/admin/wallet/list', method: 'get', params })
}

export function getWalletTransactionsAPI(walletId: number, params: { pageNum: number; pageSize: number }) {
  return http<WalletTransactionListResponse>({
    url: `/api/admin/wallet/${walletId}/transactions`,
    method: 'get',
    params
  })
}

export function depositAPI(id: number, amount: number) {
  return http<Wallet>({ url: `/api/admin/wallet/${id}/deposit`, method: 'post', data: { amount } })
}

export function withdrawAPI(id: number, amount: number) {
  return http<Wallet>({ url: `/api/admin/wallet/${id}/withdraw`, method: 'post', data: { amount } })
}

export function freezeWalletAPI(id: number) {
  return http<Wallet>({ url: `/api/admin/wallet/${id}/freeze`, method: 'post' })
}

export function activateWalletAPI(id: number) {
  return http<Wallet>({ url: `/api/admin/wallet/${id}/unfreeze`, method: 'post' })
}

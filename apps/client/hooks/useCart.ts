import { useCallback, useEffect, useMemo, useRef, useState } from 'react'
import { cartApi } from '@/api/generated'
import type { CartItemDTO } from '@/src/generated/api/models'
import { useAuth } from '@/contexts/AuthContext'
import { ApiError, ErrorCodes } from '@/lib/api/errors'

export interface UseCartResult {
  items: CartItemDTO[]
  loading: boolean
  error: string | null
  fetchCart: () => Promise<void>
  addItem: (item: CartItemDTO) => Promise<number>
  updateQuantity: (id: number, quantity: number) => Promise<number>
  removeItems: (ids: number[]) => Promise<number>
  clearCart: () => Promise<number>
}

type CartFlowContext = {
  authLoading: boolean
  userId: number | null
  requestIdRef: { current: number }
  currentUserIdRef: { current: number | null }
  setItems: (value: CartItemDTO[]) => void
  setLoading: (value: boolean) => void
  setError: (value: string | null) => void
}

function requireUserId(userId: number | null) {
  if (!userId) throw new ApiError('Authentication required', ErrorCodes.USER_TOKEN_INVALID, 401)
  return userId
}

async function runCartAction<T>(ctx: CartFlowContext, fallbackMessage: string, execute: (currentUserId: number) => Promise<T>): Promise<T> {
  const currentUserId = requireUserId(ctx.userId)
  const isCurrentUser = () => ctx.currentUserIdRef.current === currentUserId
  if (!isCurrentUser()) throw new ApiError('Cart account changed', ErrorCodes.USER_TOKEN_INVALID, 401)
  ctx.setLoading(true)
  ctx.setError(null)
  try {
    return await execute(currentUserId)
  } catch (error: unknown) {
    if (isCurrentUser()) ctx.setError(error instanceof Error ? error.message : fallbackMessage)
    throw error
  } finally {
    if (isCurrentUser()) ctx.setLoading(false)
  }
}

async function loadCartFlow(ctx: CartFlowContext, userId: number, isCurrent: () => boolean) {
  ctx.setLoading(true)
  ctx.setError(null)
  try {
    const response = await cartApi.list15({ xUserId: userId })
    if (isCurrent()) ctx.setItems(response.data ?? [])
  } catch (error: unknown) {
    if (isCurrent()) ctx.setError(error instanceof Error ? error.message : 'Failed to fetch cart')
  } finally {
    if (isCurrent()) ctx.setLoading(false)
  }
}

async function fetchCartFlow(ctx: CartFlowContext) {
  const requestId = ++ctx.requestIdRef.current
  const isCurrent = () => requestId === ctx.requestIdRef.current && ctx.currentUserIdRef.current === ctx.userId
  if (ctx.authLoading || ctx.currentUserIdRef.current !== ctx.userId) return
  if (!ctx.userId) {
    ctx.setItems([])
    ctx.setError(null)
    ctx.setLoading(false)
    return
  }
  await loadCartFlow(ctx, ctx.userId, isCurrent)
}

async function addCartItem(ctx: CartFlowContext, fetchCart: () => Promise<void>, item: CartItemDTO): Promise<number> {
  return runCartAction(ctx, 'Failed to add item', async currentUserId => {
    const response = await cartApi.add({ xUserId: currentUserId, cartItemDTO: item })
    const cartItemId = response.data
    if (typeof cartItemId !== 'number' || !Number.isSafeInteger(cartItemId) || cartItemId <= 0) throw new Error('Invalid cart item response')
    await fetchCart()
    return cartItemId
  })
}

async function updateCartQuantity(ctx: CartFlowContext, fetchCart: () => Promise<void>, id: number, quantity: number): Promise<number> {
  return runCartAction(ctx, 'Failed to update quantity', async currentUserId => {
    const response = await cartApi.updateQuantity({ xUserId: currentUserId, id, quantity })
    const result = response.data ?? 0
    if (result > 0) await fetchCart()
    return result
  })
}

async function removeCartItems(ctx: CartFlowContext, fetchCart: () => Promise<void>, ids: number[]): Promise<number> {
  return runCartAction(ctx, 'Failed to remove items', async currentUserId => {
    const response = await cartApi.delete14({ xUserId: currentUserId, ids })
    const result = response.data ?? 0
    if (result > 0) await fetchCart()
    return result
  })
}

async function clearCartAction(ctx: CartFlowContext): Promise<number> {
  return runCartAction(ctx, 'Failed to clear cart', async currentUserId => {
    const response = await cartApi.clear({ xUserId: currentUserId })
    const result = response.data ?? 0
    if (result > 0 && ctx.currentUserIdRef.current === currentUserId) ctx.setItems([])
    return result
  })
}

function useCartReset(authLoading: boolean, userId: number | null, ctx: Pick<CartFlowContext, 'requestIdRef' | 'setItems' | 'setError' | 'setLoading'>) {
  useEffect(() => {
    ctx.requestIdRef.current += 1
    ctx.setItems([])
    ctx.setError(null)
    ctx.setLoading(authLoading)
    return () => { ctx.requestIdRef.current += 1 }
  }, [authLoading, userId, ctx])
}

function useCartActions(ctx: CartFlowContext) {
  const fetchCart = useCallback(() => fetchCartFlow(ctx), [ctx])
  const addItem = useCallback((item: CartItemDTO) => addCartItem(ctx, fetchCart, item), [ctx, fetchCart])
  const updateQuantity = useCallback((id: number, quantity: number) => updateCartQuantity(ctx, fetchCart, id, quantity), [ctx, fetchCart])
  const removeItems = useCallback((ids: number[]) => removeCartItems(ctx, fetchCart, ids), [ctx, fetchCart])
  const clearCart = useCallback(() => clearCartAction(ctx), [ctx])
  return { fetchCart, addItem, updateQuantity, removeItems, clearCart }
}

export function useCart(): UseCartResult {
  const { userId, isLoading: authLoading } = useAuth()
  const [items, setItems] = useState<CartItemDTO[]>([])
  const [loading, setLoading] = useState(true)
  const [error, setError] = useState<string | null>(null)
  const requestIdRef = useRef(0)
  const currentUserIdRef = useRef(userId)
  currentUserIdRef.current = userId
  const ctx = useMemo<CartFlowContext>(() => ({ authLoading, userId, requestIdRef, currentUserIdRef, setItems, setLoading, setError }), [authLoading, userId])
  useCartReset(authLoading, userId, ctx)
  const actions = useCartActions(ctx)
  return { items, loading, error, ...actions }
}

import { useState, useCallback, useEffect, useMemo, useRef } from 'react'
import { useAuth } from '@/contexts/AuthContext'
import { apiClient } from '@/lib/api'
import { assertSuccess } from '@/lib/api/errors'

export interface Conversation {
  id: string
  sessionId: string
  customerId: number
  agentId: number | null
  status: string
  channel: string
  productId: number | null
  orderId: number | null
  createTime: string
  satisfactionScore: number | null
}

export interface CsMessage {
  id: string
  sessionId: string
  messageId: string
  senderType: string
  senderId: number
  msgType: string
  content: string
  timestamp: string
  readStatus: boolean
}

interface ApiResponse<T> {
  code: string
  message?: string
  data: T
}

type ConversationContext = {
  userId: number | null
  authLoading: boolean
  currentUserId: { current: number | null }
  conversationRequestId: { current: number }
  setConversations: React.Dispatch<React.SetStateAction<Conversation[]>>
  setLoading: (value: boolean) => void
}

async function loadMyConversations(ctx: ConversationContext, requestId: number, requestUserId: number) {
  const isCurrent = () => requestId === ctx.conversationRequestId.current && ctx.currentUserId.current === requestUserId
  try {
    const response = await apiClient.get<ApiResponse<Conversation[]>>('/cs/conversation/my')
    assertSuccess(response)
    if (isCurrent()) ctx.setConversations(response.data ?? [])
  } catch (error: unknown) {
    if (isCurrent()) {
      console.error('Failed to load conversations:', error)
      ctx.setConversations([])
    }
  } finally {
    if (requestId === ctx.conversationRequestId.current) ctx.setLoading(false)
  }
}

async function fetchMyConversationsFlow(ctx: ConversationContext) {
  if (ctx.authLoading) return
  const requestId = ++ctx.conversationRequestId.current
  const requestUserId = ctx.userId
  if (!requestUserId) {
    ctx.setConversations([])
    ctx.setLoading(false)
    return
  }
  ctx.setLoading(true)
  await loadMyConversations(ctx, requestId, requestUserId)
}

async function createConversationFlow(ctx: ConversationContext, channel: string, productId?: number, orderId?: number): Promise<Conversation | null> {
  const requestUserId = ctx.userId
  if (!requestUserId) return null
  try {
    const response = await apiClient.post<ApiResponse<Conversation>>('/cs/conversation/create', { channel, productId, orderId })
    assertSuccess(response)
    if (response.data && ctx.currentUserId.current === requestUserId) {
      ctx.setConversations(previous => [response.data, ...previous])
      return response.data
    }
    return null
  } catch (error: unknown) {
    console.error('Failed to create conversation:', error)
    return null
  }
}

async function fetchMessagesFlow(ctx: ConversationContext, sessionId: string): Promise<CsMessage[]> {
  if (!ctx.userId) return []
  try {
    const response = await apiClient.get<ApiResponse<CsMessage[]>>('/cs/message/list?sessionId=' + encodeURIComponent(sessionId))
    assertSuccess(response)
    return ctx.currentUserId.current === ctx.userId ? response.data ?? [] : []
  } catch (error: unknown) {
    console.error('Failed to load conversation messages:', error)
    return []
  }
}

async function sendMessageFlow(ctx: ConversationContext, sessionId: string, msgType: string, content: string): Promise<CsMessage | null> {
  if (!ctx.userId) return null
  try {
    const response = await apiClient.post<ApiResponse<CsMessage>>('/cs/message/send', { sessionId, senderType: 'CUSTOMER', senderId: ctx.userId, msgType, content })
    assertSuccess(response)
    return ctx.currentUserId.current === ctx.userId ? response.data ?? null : null
  } catch (error: unknown) {
    console.error('Failed to send conversation message:', error)
    return null
  }
}

async function closeConversationFlow(ctx: ConversationContext, sessionId: string) {
  if (!ctx.userId) return
  try {
    const response = await apiClient.post<ApiResponse<void>>('/cs/conversation/close?sessionId=' + encodeURIComponent(sessionId), {})
    assertSuccess(response)
    if (ctx.currentUserId.current === ctx.userId) ctx.setConversations(previous => previous.filter(conversation => conversation.sessionId !== sessionId))
  } catch (error: unknown) {
    console.error('Failed to close conversation:', error)
  }
}

async function rateConversationFlow(ctx: ConversationContext, sessionId: string, score: number) {
  if (!ctx.userId) return
  try {
    const response = await apiClient.post<ApiResponse<void>>('/cs/conversation/rate?sessionId=' + encodeURIComponent(sessionId) + '&score=' + score, {})
    assertSuccess(response)
  } catch (error: unknown) {
    console.error('Failed to rate conversation:', error)
  }
}

function useConversationLifecycle(ctx: ConversationContext, fetchMyConversations: () => Promise<void>) {
  useEffect(() => {
    ctx.conversationRequestId.current += 1
    ctx.setConversations([])
    ctx.setLoading(Boolean(ctx.userId) || ctx.authLoading)
    void fetchMyConversations()
    return () => { ctx.conversationRequestId.current += 1 }
  }, [ctx.authLoading, ctx.userId, fetchMyConversations])
}

export function useConversation() {
  const { userId, isLoading: authLoading } = useAuth()
  const [conversations, setConversations] = useState<Conversation[]>([])
  const [loading, setLoading] = useState(true)
  const currentUserId = useRef(userId)
  currentUserId.current = userId
  const conversationRequestId = useRef(0)
  const ctx = useMemo<ConversationContext>(() => ({ userId, authLoading, currentUserId, conversationRequestId, setConversations, setLoading }), [userId, authLoading])
  const fetchMyConversations = useCallback(() => fetchMyConversationsFlow(ctx), [ctx])
  const createConversation = useCallback((channel: string, productId?: number, orderId?: number) => createConversationFlow(ctx, channel, productId, orderId), [ctx])
  const fetchMessages = useCallback((sessionId: string) => fetchMessagesFlow(ctx, sessionId), [ctx])
  const sendMessage = useCallback((sessionId: string, msgType: string, content: string) => sendMessageFlow(ctx, sessionId, msgType, content), [ctx])
  const closeConversation = useCallback((sessionId: string) => closeConversationFlow(ctx, sessionId), [ctx])
  const rateConversation = useCallback((sessionId: string, score: number) => rateConversationFlow(ctx, sessionId, score), [ctx])
  useConversationLifecycle(ctx, fetchMyConversations)
  return { conversations, loading, fetchMyConversations, createConversation, fetchMessages, sendMessage, closeConversation, rateConversation }
}

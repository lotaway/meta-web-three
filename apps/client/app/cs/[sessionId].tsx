import React, { useState, useEffect, useRef, useCallback } from 'react'
import { View, Text, FlatList, TextInput, TouchableOpacity, StyleSheet, KeyboardAvoidingView, Platform } from 'react-native'
import { Stack, useLocalSearchParams } from 'expo-router'
import { useTranslation } from 'react-i18next'
import { useConversation } from '@/hooks/useConversation'
import type { CsMessage } from '@/hooks/useConversation'
import { useWebSocket } from '@/hooks/useWebSocket'
import { Colors } from '@/constants/Colors'
import { useColorScheme } from '@/hooks/useColorScheme'

type AppColors = typeof Colors.light
type Translate = ReturnType<typeof useTranslation>['t']
type SetMessages = React.Dispatch<React.SetStateAction<CsMessage[]>>
type SetString = React.Dispatch<React.SetStateAction<string>>
type ChatOn = ReturnType<typeof useWebSocket>['on']
type FlatListRef = React.RefObject<FlatList>
type RouteSessionId = string | undefined

function asRecord(value: unknown): Record<string, unknown> | null {
  return typeof value === 'object' && value !== null && !Array.isArray(value)
    ? value as Record<string, unknown>
    : null
}

function toText(value: unknown): string {
  if (typeof value === 'string') return value
  if (typeof value === 'number' && Number.isFinite(value)) return String(value)
  return ''
}

function buildIncomingMessage(value: unknown, sessionId: string): CsMessage {
  const data = asRecord(value)
  const messageId = toText(data?.messageId)
  return {
    id: messageId || Date.now().toString(),
    sessionId,
    messageId,
    senderType: toText(data?.senderType) || 'AGENT',
    senderId: typeof data?.senderId === 'number' ? data.senderId : 0,
    msgType: toText(data?.msgType) || 'TEXT',
    content: toText(data?.content),
    timestamp: toText(data?.timestamp) || new Date().toISOString(),
    readStatus: false,
  }
}

function buildSystemMessage(value: unknown, sessionId: string): CsMessage {
  const data = asRecord(value)
  return {
    id: Date.now().toString(),
    sessionId,
    messageId: '',
    senderType: 'SYSTEM',
    senderId: 0,
    msgType: 'SYSTEM',
    content: toText(data?.content),
    timestamp: new Date().toISOString(),
    readStatus: false,
  }
}

function registerChatListeners(sessionId: string, on: ChatOn, setMessages: SetMessages, setAgentName: SetString) {
  const unsub = on('NEW_MESSAGE', (data: unknown) => {
    setMessages((prev) => [...prev, buildIncomingMessage(data, sessionId)])
  })
  const unsub2 = on('SESSION_ASSIGNED', (data: unknown) => {
    setAgentName(toText(asRecord(data)?.agentName))
  })
  const unsub3 = on('SYSTEM', (data: unknown) => {
    setMessages((prev) => [...prev, buildSystemMessage(data, sessionId)])
  })
  return () => { unsub(); unsub2(); unsub3() }
}

async function submitChatMessage(sessionId: string, text: string, sendMessage: ReturnType<typeof useConversation>['sendMessage'], setMessages: SetMessages, isCurrent: () => boolean) {
  const msg = await sendMessage(sessionId, 'TEXT', text)
  if (msg && isCurrent()) {
    setMessages(previous => [...previous, msg])
  }
}

function useChatState() {
  const [messages, setMessages] = useState<CsMessage[]>([])
  const [inputText, setInputText] = useState('')
  const [agentName, setAgentName] = useState('')
  const flatListRef = useRef<FlatList>(null)
  return { messages, setMessages, inputText, setInputText, agentName, setAgentName, flatListRef }
}

type ChatState = ReturnType<typeof useChatState>

function useChatSessionMessages(sessionId: RouteSessionId, state: ChatState, fetchMessages: ReturnType<typeof useConversation>['fetchMessages']) {
  useEffect(() => {
    let active = true
    state.setMessages([])
    state.setAgentName('')
    if (sessionId) fetchMessages(sessionId).then(messages => { if (active) state.setMessages(messages) })
    return () => { active = false }
  }, [sessionId, fetchMessages])
}

function useChatSessionListeners(sessionId: RouteSessionId, state: ChatState, on: ChatOn) {
  useEffect(() => registerChatListeners(sessionId || '', on, state.setMessages, state.setAgentName), [on, sessionId])
}

function useChatAutoScroll(state: ChatState) {
  useEffect(() => {
    state.flatListRef.current?.scrollToEnd({ animated: true })
  }, [state.messages])
}

function useChatEffects(sessionId: RouteSessionId, state: ChatState, fetchMessages: ReturnType<typeof useConversation>['fetchMessages'], on: ChatOn) {
  useChatSessionMessages(sessionId, state, fetchMessages)
  useChatSessionListeners(sessionId, state, on)
  useChatAutoScroll(state)
}

function useChatHandlers(sessionId: RouteSessionId, state: ChatState, sendMessage: ReturnType<typeof useConversation>['sendMessage'], closeConversation: ReturnType<typeof useConversation>['closeConversation'], currentSessionId: React.MutableRefObject<RouteSessionId>) {
  const handleSend = useCallback(async () => {
    if (!state.inputText.trim() || !sessionId) return
    const text = state.inputText.trim()
    state.setInputText('')
    await submitChatMessage(sessionId, text, sendMessage, state.setMessages, () => currentSessionId.current === sessionId)
  }, [state.inputText, sessionId, sendMessage])
  const handleClose = useCallback(async () => {
    if (!sessionId) return
    await closeConversation(sessionId)
  }, [sessionId, closeConversation])
  return { handleSend, handleClose }
}

function useChatController() {
  const { sessionId } = useLocalSearchParams<{ sessionId: string }>()
  const currentSessionId = useRef<RouteSessionId>(sessionId)
  currentSessionId.current = sessionId
  const { t } = useTranslation()
  const colorScheme = useColorScheme()
  const colors = Colors[colorScheme ?? 'light']
  const { fetchMessages, sendMessage, closeConversation } = useConversation()
  const { connected, on } = useWebSocket(sessionId || null)
  const state = useChatState()
  useChatEffects(sessionId, state, fetchMessages, on)
  return { t, colors, connected, sessionId, ...state, ...useChatHandlers(sessionId, state, sendMessage, closeConversation, currentSessionId) }
}

interface ChatViewProps extends ChatState, ReturnType<typeof useChatHandlers> {
  t: Translate
  colors: AppColors
  connected: boolean
}

function SystemMessageRow({ item }: { item: CsMessage }) {
  return (
    <View style={styles.systemRow}>
      <Text style={styles.systemText}>{item.content}</Text>
    </View>
  )
}

function ChatBubble({ item, colors }: { item: CsMessage; colors: AppColors }) {
  const isCustomer = item.senderType === 'CUSTOMER'
  return (
    <View style={[styles.msgRow, isCustomer ? styles.msgRight : styles.msgLeft]}>
      <View style={[styles.bubble, { backgroundColor: isCustomer ? colors.tint : (colors.card || '#fff') }]}>
        <Text style={{ color: isCustomer ? '#fff' : colors.text }}>{item.content}</Text>
        <Text style={[styles.msgTime, { color: isCustomer ? 'rgba(255,255,255,0.7)' : (colors.icon || '#999') }]}>
          {new Date(item.timestamp).toLocaleTimeString()}
        </Text>
      </View>
    </View>
  )
}

function MessageItem({ item, colors }: { item: CsMessage; colors: AppColors }) {
  if (item.senderType === 'SYSTEM') return <SystemMessageRow item={item} />
  return <ChatBubble item={item} colors={colors} />
}

function StatusBadge({ connected, colors, t }: Pick<ChatViewProps, 'connected' | 'colors' | 't'>) {
  return (
    <View style={styles.statusBar}>
      <View style={[styles.dot, { backgroundColor: connected ? '#52c41a' : '#ff4d4f' }]} />
      <Text style={{ fontSize: 12, color: colors.icon || '#999' }}>
        {connected ? (t('cs.connected')) : (t('cs.disconnected'))}
      </Text>
    </View>
  )
}

function ChatInputBar({ colors, t, inputText, setInputText, handleSend }: Pick<ChatViewProps, 'colors' | 't' | 'inputText' | 'setInputText' | 'handleSend'>) {
  return (
    <View style={[styles.inputBar, { borderTopColor: colors.border || '#eee' }]}>
      <TextInput
        style={[styles.input, { backgroundColor: colors.card || '#fff', color: colors.text, borderColor: colors.border || '#ddd' }]}
        value={inputText} onChangeText={setInputText}
        placeholder={t('cs.input_placeholder')} accessibilityLabel={t('cs.input_placeholder')} multiline
      />
      <TouchableOpacity style={[styles.sendBtn, { backgroundColor: colors.tint }]} onPress={handleSend} accessibilityRole="button" accessibilityLabel={t('common.send')}>
        <Text style={styles.sendText}>{t('common.send')}</Text>
      </TouchableOpacity>
    </View>
  )
}

function ChatView(props: ChatViewProps) {
  const { colors, t, connected, agentName, messages, inputText, setInputText, flatListRef, handleClose, handleSend } = props
  return (
    <KeyboardAvoidingView style={[styles.container, { backgroundColor: colors.background }]} behavior={Platform.OS === 'ios' ? 'padding' : undefined}>
      <Stack.Screen options={{
        title: agentName || (t('cs.customer_service')),
        headerRight: () => (
          <TouchableOpacity onPress={handleClose} accessibilityRole="button" accessibilityLabel={t('cs.close')}>
            <Text style={{ color: colors.tint, marginRight: 12 }}>{t('cs.close')}</Text>
          </TouchableOpacity>
        ),
      }} />
      <StatusBadge connected={connected} colors={colors} t={t} />
      <FlatList ref={flatListRef} data={messages} renderItem={({ item }) => <MessageItem item={item} colors={colors} />} keyExtractor={(item) => item.messageId || item.id} contentContainerStyle={styles.listContent} onContentSizeChange={() => flatListRef.current?.scrollToEnd({ animated: true })} />
      <ChatInputBar colors={colors} t={t} inputText={inputText} setInputText={setInputText} handleSend={handleSend} />
    </KeyboardAvoidingView>
  )
}

export default function ChatScreen() {
  const controller = useChatController()
  return <ChatView {...controller} />
}

const styles = StyleSheet.create({
  container: { flex: 1 },
  statusBar: { flexDirection: 'row', alignItems: 'center', paddingHorizontal: 16, paddingVertical: 6, gap: 6 },
  dot: { width: 8, height: 8, borderRadius: 4 },
  listContent: { padding: 16 },
  msgRow: { marginBottom: 12, flexDirection: 'row' },
  msgLeft: { justifyContent: 'flex-start' },
  msgRight: { justifyContent: 'flex-end' },
  bubble: { maxWidth: '75%', padding: 10, borderRadius: 12, },
  msgTime: { fontSize: 10, marginTop: 4, textAlign: 'right' },
  systemRow: { alignItems: 'center', marginVertical: 8 },
  systemText: { fontSize: 12, color: '#999', fontStyle: 'italic' },
  inputBar: { flexDirection: 'row', padding: 12, borderTopWidth: StyleSheet.hairlineWidth, alignItems: 'flex-end' },
  input: { flex: 1, borderWidth: 1, borderRadius: 8, paddingHorizontal: 12, paddingVertical: 8, maxHeight: 100 },
  sendBtn: { marginLeft: 8, paddingHorizontal: 16, paddingVertical: 10, borderRadius: 8, },
  sendText: { color: '#fff', fontWeight: '500' },
})

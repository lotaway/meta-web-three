<template>
  <div class="cs-dashboard">
    <div class="cs-toolbar">
      <el-select v-model="currentAgentId" :placeholder="t('cs.dashboard.selectAgent')" @change="switchAgent">
        <el-option v-for="a in agents" :key="a.id" :label="a.nickname" :value="a.id" />
      </el-select>
      <el-tag v-if="csStore.wsConnected" type="success">{{ t('cs.dashboard.connected') }}</el-tag>
      <el-tag v-else type="danger">{{ t('cs.dashboard.notConnected') }}</el-tag>
      <el-button size="small" :loading="statusLoading" :disabled="!agent" @click="toggleStatus">{{ agent?.status === 'ONLINE' ? t('cs.agents.offline') : t('cs.agents.online') }}</el-button>
      <span class="cs-load">{{ t('cs.agents.currentLoad') }} {{ agent?.currentLoad }}/{{ agent?.maxConcurrent }}</span>
    </div>
    <div class="cs-body">
      <div class="cs-sidebar-left">
        <el-tabs>
          <el-tab-pane :label="t('cs.dashboard.queuing')">
            <el-scrollbar>
              <div v-for="c in queuingList" :key="c.sessionId" class="cs-conv-item" role="button" tabindex="0" @click="selectConversation(c)" @keydown.enter.prevent="selectConversation(c)" @keydown.space.prevent="selectConversation(c)">
                <div class="cs-conv-header">
                  <span class="cs-conv-user">{{ t('cs.user') }} {{ c.customerId }}</span>
                  <el-tag size="small" type="warning">{{ c.channel }}</el-tag>
                </div>
                <div class="cs-conv-time">{{ formatTime(c.createTime) }}</div>
              </div>
              <el-empty v-if="queuingList.length === 0" :description="t('cs.dashboard.noQueuing')" />
            </el-scrollbar>
          </el-tab-pane>
          <el-tab-pane :label="t('mes.productionTask.statusIN_PROGRESS')">
            <el-scrollbar>
              <div v-for="c in activeList" :key="c.sessionId" class="cs-conv-item active" role="button" tabindex="0" @click="selectConversation(c)" @keydown.enter.prevent="selectConversation(c)" @keydown.space.prevent="selectConversation(c)">
                <div class="cs-conv-header">
                  <span class="cs-conv-user">{{ t('cs.user') }} {{ c.customerId }}</span>
                </div>
                <div class="cs-conv-time">{{ formatTime(c.activeTime) }}</div>
              </div>
              <el-empty v-if="activeList.length === 0" :description="t('cs.dashboard.noActive')" />
            </el-scrollbar>
          </el-tab-pane>
        </el-tabs>
      </div>
      <div class="cs-chat-area">
        <template v-if="currentSession">
          <div class="cs-chat-header">
            {{ t('cs.dashboard.session') }} {{ currentSession.sessionId }}...
            <el-button size="small" type="danger" plain :loading="closing" @click="handleClose">{{ t('cs.dashboard.endSession') }}</el-button>
          </div>
          <el-scrollbar ref="chatScroll" class="cs-messages" >
            <div v-for="msg in messages" :key="msg.messageId" class="cs-msg-row"
              :class="{ 'cs-msg-agent': msg.senderType === 'AGENT', 'cs-msg-customer': msg.senderType === 'CUSTOMER' }">
              <div class="cs-msg-bubble">
                <div class="cs-msg-sender">{{ msg.senderType }}</div>
                <div v-if="msg.msgType === 'PRODUCT_CARD'" class="cs-msg-card">{{ t('cs.dashboard.productCard') }} {{ msg.content }}</div>
                <div v-else-if="msg.msgType === 'ORDER_CARD'" class="cs-msg-card">{{ t('cs.dashboard.orderCard') }} {{ msg.content }}</div>
                <div v-else>{{ msg.content }}</div>
                <div class="cs-msg-time">{{ formatTime(msg.timestamp) }}</div>
              </div>
            </div>
          </el-scrollbar>
          <div class="cs-input-area">
            <el-popover placement="top" trigger="click" width="300">
              <template #reference>
                <el-button size="small">{{ t('cs.dashboard.quickReply') }}</el-button>
              </template>
              <el-scrollbar max-height="250">
                <div v-for="(r, index) in quickReplies" :key="r.id ?? index" class="cs-qr-item" role="button" tabindex="0" @click="insertQuickReply(r.content)" @keydown.enter.prevent="insertQuickReply(r.content)" @keydown.space.prevent="insertQuickReply(r.content)">
                  {{ r.title }}
                </div>
              </el-scrollbar>
            </el-popover>
            <el-input v-model="inputText" type="textarea" :rows="3" :placeholder="t('cs.dashboard.inputMessage')" @keydown.enter.ctrl="handleSend" />
            <el-button type="primary" :loading="sending" :disabled="!inputText.trim() || sending" @click="handleSend">{{ t('cs.dashboard.send') }}</el-button>
          </div>
        </template>
        <el-empty v-else  :description="t('cs.dashboard.selectSession')" />
      </div>
      <div class="cs-sidebar-right">
        <template v-if="currentSession">
          <el-descriptions :title="t('cs.dashboard.userInfo')" :column="1" size="small" border>
            <el-descriptions-item :label="t('cs.dashboard.userId')">{{ currentSession.customerId }}</el-descriptions-item>
            <el-descriptions-item :label="t('cs.dashboard.channel')">{{ currentSession.channel }}</el-descriptions-item>
            <el-descriptions-item v-if="currentSession.productId" :label="t('cs.dashboard.productId')">{{ currentSession.productId }}</el-descriptions-item>
            <el-descriptions-item v-if="currentSession.orderId" :label="t('cs.dashboard.orderId')">{{ currentSession.orderId }}</el-descriptions-item>
            <el-descriptions-item :label="t('mes.processRoute.status')">{{ currentSession.status }}</el-descriptions-item>
            <el-descriptions-item :label="t('mes.processRoute.createdAt')">{{ formatTime(currentSession.createTime) }}</el-descriptions-item>
          </el-descriptions>
        </template>
      </div>
    </div>
  </div>
</template>

<script setup lang="ts">
import { ref, onMounted, onBeforeUnmount } from 'vue'
import { useCsStore } from '@/stores/cs'
import { useUserStore } from '@/stores/user'
import {
  getQueuingConversationsAPI,
  getAgentConversationsAPI,
  closeConversationAPI,
  getMessagesAPI,
  sendMessageAPI,
  agentOnlineAPI,
  agentOfflineAPI,
  getMyAgentAPI,
  getAgentInfoAPI,
  getQuickReplyListAPI,
} from '@/apis/cs'
import type { Conversation, CsMessage, Agent, QuickReply } from '@/apis/cs'
import { ElMessage, ElScrollbar } from 'element-plus'
import { useI18n } from 'vue-i18n'

const { t } = useI18n()
const csStore = useCsStore()
const userStore = useUserStore()
const agents = ref<Agent[]>([])
const agent = ref<Agent | null>(null)
const currentAgentId = ref<number>(0)
const queuingList = ref<Conversation[]>([])
const activeList = ref<Conversation[]>([])
const currentSession = ref<Conversation | null>(null)
const messages = ref<CsMessage[]>([])
const inputText = ref('')
const quickReplies = ref<QuickReply[]>([])
const chatScroll = ref<InstanceType<typeof ElScrollbar> | null>(null)
const statusLoading = ref(false)
const sending = ref(false)
const closing = ref(false)
let disposed = false
let agentRequestId = 0
let queueRequestId = 0
let activeRequestId = 0
let messageRequestId = 0
let scrollTimer: ReturnType<typeof setTimeout> | undefined

const scheduleScrollToBottom = () => {
  if (scrollTimer) clearTimeout(scrollTimer)
  scrollTimer = setTimeout(() => {
    scrollTimer = undefined
    if (!disposed) chatScroll.value?.setScrollTop(99999)
  }, 100)
}

const loadAgents = async () => {
  try {
    const response = await getMyAgentAPI()
    if (disposed) return
    agents.value = response.data ? [response.data] : []
    if (response.data) await switchAgent(response.data.id)
  } catch (error: unknown) {
    if (disposed) return
    console.error('Failed to load customer service agents:', error)
    ElMessage.error(t('message.operationFailed'))
  }
}

const loadQueuing = async () => {
  const requestId = ++queueRequestId
  try {
    const response = await getQueuingConversationsAPI()
    if (!disposed && requestId === queueRequestId) queuingList.value = response.data ?? []
  } catch (error: unknown) {
    if (disposed || requestId !== queueRequestId) return
    console.error('Failed to load queued conversations:', error)
    ElMessage.error(t('message.operationFailed'))
  }
}

const loadActive = async (agentId: number) => {
  const requestId = ++activeRequestId
  try {
    const response = await getAgentConversationsAPI(agentId)
    if (!disposed && requestId === activeRequestId && currentAgentId.value === agentId) {
      activeList.value = response.data ?? []
    }
  } catch (error: unknown) {
    if (disposed || requestId !== activeRequestId) return
    console.error('Failed to load active conversations:', error)
    ElMessage.error(t('message.operationFailed'))
  }
}

const loadQuickReplies = async () => {
  try {
    const response = await getQuickReplyListAPI()
    if (!disposed) quickReplies.value = response.data ?? []
  } catch (error: unknown) {
    if (disposed) return
    console.error('Failed to load quick replies:', error)
    ElMessage.error(t('message.operationFailed'))
  }
}

const connectAgentSocket = (agentId: number) => {
  const token = userStore.userInfo.token.replace(/^Bearer\s+/i, '').trim()
  csStore.connect(agentId, token)
}

const switchAgent = async (id: number) => {
  const requestId = ++agentRequestId
  csStore.disconnect()
  currentSession.value = null
  messages.value = []
  try {
    const response = await getAgentInfoAPI(id)
    if (disposed || requestId !== agentRequestId) return
    agent.value = response.data
    currentAgentId.value = id
    if (response.data.status === 'ONLINE') connectAgentSocket(id)
    await loadActive(id)
  } catch (error: unknown) {
    if (disposed || requestId !== agentRequestId) return
    console.error('Failed to switch customer service agent:', error)
    ElMessage.error(t('message.operationFailed'))
  }
}

const applyAgentStatus = async (currentAgent: Agent) => {
  if (currentAgent.status === 'ONLINE') {
    await agentOfflineAPI(currentAgent.id)
    csStore.disconnect()
    if (!disposed && agent.value?.id === currentAgent.id) agent.value.status = 'OFFLINE'
    return
  }
  await agentOnlineAPI(currentAgent.id)
  if (!disposed && agent.value?.id === currentAgent.id) {
    agent.value.status = 'ONLINE'
    connectAgentSocket(currentAgent.id)
  }
}

const reportAgentStatusFailure = (error: unknown) => {
  if (disposed) return
  console.error('Failed to update customer service agent status:', error)
  ElMessage.error(t('message.operationFailed'))
}

const toggleStatus = async () => {
  const currentAgent = agent.value
  if (!currentAgent || statusLoading.value) return
  statusLoading.value = true
  try {
    await applyAgentStatus(currentAgent)
  } catch (error: unknown) {
    reportAgentStatusFailure(error)
  } finally {
    statusLoading.value = false
  }
}

const selectConversation = async (conversation: Conversation) => {
  const requestId = ++messageRequestId
  currentSession.value = conversation
  messages.value = []
  try {
    const response = await getMessagesAPI(conversation.sessionId)
    if (disposed || requestId !== messageRequestId
      || currentSession.value?.sessionId !== conversation.sessionId) return
    messages.value = response.data ?? []
    scheduleScrollToBottom()
  } catch (error: unknown) {
    if (disposed || requestId !== messageRequestId) return
    console.error('Failed to load customer service messages:', error)
    ElMessage.error(t('message.operationFailed'))
  }
}

const handleSend = async () => {
  const session = currentSession.value
  const currentAgent = agent.value
  const content = inputText.value.trim()
  if (!content || !session || !currentAgent || sending.value) return
  sending.value = true
  try {
    const response = await sendMessageAPI(session.sessionId, 'AGENT', currentAgent.id, 'TEXT', content)
    if (disposed || currentSession.value?.sessionId !== session.sessionId) return
    if (response.data) messages.value.push(response.data)
    if (inputText.value.trim() === content) inputText.value = ''
    scheduleScrollToBottom()
  } catch (error: unknown) {
    if (disposed) return
    console.error('Failed to send customer service message:', error)
    ElMessage.error(t('message.operationFailed'))
  } finally {
    sending.value = false
  }
}

const handleClose = async () => {
  const session = currentSession.value
  if (!session || closing.value) return
  closing.value = true
  try {
    await closeConversationAPI(session.sessionId)
    if (disposed || currentSession.value?.sessionId !== session.sessionId) return
    ElMessage.success(t('cs.sessionEnded'))
    currentSession.value = null
    messages.value = []
    if (agent.value) await loadActive(agent.value.id)
  } catch (error: unknown) {
    if (disposed) return
    console.error('Failed to close customer service session:', error)
    ElMessage.error(t('message.operationFailed'))
  } finally {
    closing.value = false
  }
}

const insertQuickReply = (content: string) => {
  inputText.value = content
}

const formatTime = (value: string) => value ? new Date(value).toLocaleString() : ''

onMounted(async () => {
  await Promise.all([loadAgents(), loadQueuing(), loadQuickReplies()])
})

onBeforeUnmount(() => {
  disposed = true
  agentRequestId++
  queueRequestId++
  activeRequestId++
  messageRequestId++
  if (scrollTimer) clearTimeout(scrollTimer)
  csStore.disconnect()
})
</script>

<style scoped>
.cs-dashboard { height: calc(100vh - 100px); display: flex; flex-direction: column; }
.cs-toolbar { display: flex; align-items: center; gap: 12px; padding: 8px 16px; background: #fff; border-bottom: 1px solid #dcdfe6; }
.cs-load { margin-left: auto; font-size: 13px; color: #909399; }
.cs-body { display: flex; flex: 1; overflow: hidden; }
.cs-sidebar-left { width: 260px; border-right: 1px solid #dcdfe6; background: #fff; }
.cs-conv-item { padding: 10px 14px; cursor: pointer; border-bottom: 1px solid #f2f2f2; }
.cs-conv-item:hover { background: #ecf5ff; }
.cs-conv-item.active { background: #f0f9eb; }
.cs-conv-header { display: flex; justify-content: space-between; align-items: center; }
.cs-conv-user { font-weight: 500; font-size: 14px; }
.cs-conv-time { font-size: 12px; color: #c0c4cc; margin-top: 4px; }
.cs-chat-area { flex: 1; display: flex; flex-direction: column; background: #f5f7fa; }
.cs-chat-header { padding: 10px 16px; background: #fff; border-bottom: 1px solid #dcdfe6; display: flex; justify-content: space-between; align-items: center; }
.cs-messages { flex: 1; padding: 16px; }
.cs-msg-row { margin-bottom: 12px; display: flex; }
.cs-msg-agent { justify-content: flex-end; }
.cs-msg-customer { justify-content: flex-start; }
.cs-msg-bubble { max-width: 60%; padding: 8px 12px; border-radius: 8px; background: #fff; box-shadow: 0 1px 2px rgba(0,0,0,.1); }
.cs-msg-agent .cs-msg-bubble { background: #d9ecff; }
.cs-msg-sender { font-size: 11px; color: #909399; margin-bottom: 2px; }
.cs-msg-card { background: #f0f9eb; padding: 6px 10px; border-radius: 4px; font-size: 13px; }
.cs-msg-time { font-size: 11px; color: #c0c4cc; text-align: right; margin-top: 4px; }
.cs-input-area { display: flex; gap: 8px; padding: 12px 16px; background: #fff; border-top: 1px solid #dcdfe6; align-items: flex-end; }
.cs-input-area .el-textarea { flex: 1; }
.cs-sidebar-right { width: 260px; border-left: 1px solid #dcdfe6; background: #fff; padding: 16px; }
.cs-qr-item { padding: 6px 8px; cursor: pointer; border-bottom: 1px solid #f2f2f2; font-size: 13px; }
.cs-qr-item:hover { color: #409eff; }
.cs-conv-item:focus-visible, .cs-qr-item:focus-visible { outline: 2px solid var(--el-color-primary); outline-offset: -2px; }
.cs-conv-item, .cs-qr-item { min-height: 44px; }
.cs-msg-bubble { overflow-wrap: anywhere; }
@media (max-width: 1100px) {
  .cs-sidebar-right { display: none; }
  .cs-sidebar-left { width: 220px; flex: 0 0 220px; }
}
@media (max-width: 768px) {
  .cs-dashboard { height: calc(100vh - 100px); height: calc(100dvh - 100px); min-height: 0; }
  .cs-toolbar { flex-wrap: wrap; padding: 8px 12px; }
  .cs-load { margin-left: 0; }
  .cs-body { flex-direction: column; min-height: 0; }
  .cs-sidebar-left { width: 100%; flex: 0 0 auto; max-height: 28%; border-right: 0; border-bottom: 1px solid #dcdfe6; }
  .cs-chat-area { flex: 1; min-height: 0; }
  .cs-chat-header { padding: 8px 12px; }
  .cs-messages { padding: 10px; }
  .cs-msg-bubble { max-width: 88%; }
  .cs-input-area { flex-wrap: wrap; padding: 8px 10px; }
  .cs-input-area .el-textarea { flex: 1 1 100%; min-width: 0; }
  .cs-input-area .el-button { min-height: 40px; }
}
</style>

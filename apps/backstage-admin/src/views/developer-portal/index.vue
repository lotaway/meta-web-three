<script setup lang="ts">
import { ref, onMounted } from 'vue'
import { ElMessage, ElMessageBox } from 'element-plus'
import type { TagType } from '@/types/ui'
import { getErrorMessage } from '@/utils/errorBoundary'
import { Refresh } from '@element-plus/icons-vue'
import {
  listPendingDevelopersAPI, listApprovedDevelopersAPI,
  approveDeveloperAPI, rejectDeveloperAPI, suspendDeveloperAPI, reactivateDeveloperAPI,
  type Developer,
  listDeveloperApiKeysAPI, createApiKeyAPI, disableApiKeyAPI, enableApiKeyAPI, revokeApiKeyAPI,
  type ApiKey,
  listPendingSubscriptionsAPI, listActiveSubscriptionsAPI,
  approveSubscriptionAPI, rejectSubscriptionAPI, cancelSubscriptionAPI,
  type Subscription,
  listDeveloperOAuthAppsAPI, createOAuthAppAPI, disableOAuthAppAPI, enableOAuthAppAPI, deleteOAuthAppAPI,
  type OAuthApp,
  getCurrentUsageAPI, getDocsOpenAPIAPI, getSDKSamplesAPI,
} from '@/apis/developer-portal'
import { useI18n } from 'vue-i18n'

const { t } = useI18n()

const runPortalAction = async (
  action: () => Promise<unknown>,
  refresh: () => Promise<void>,
  successMessage: string
) => {
  try {
    await action()
    ElMessage.success(successMessage)
    await refresh()
  } catch (error: unknown) {
    console.error(error)
    ElMessage.error(getErrorMessage(error, t('message.operationFailed')))
  }
}

const runPromptAction = async (
  message: string,
  title: string,
  action: (value: string) => Promise<unknown>,
  refresh: () => Promise<void>,
  successMessage: string
) => {
  try {
    const { value } = await ElMessageBox.prompt(message, title)
    if (!value) return
    await action(value)
    ElMessage.success(successMessage)
    await refresh()
  } catch (error: unknown) {
    if (error === 'cancel') return
    console.error(error)
    ElMessage.error(getErrorMessage(error, t('message.operationFailed')))
  }
}

const activeTab = ref('developers')
const loading = ref(false)
let developersRequest = 0

const pendingDevs = ref<Developer[]>([])
const approvedDevs = ref<Developer[]>([])
const loadDevelopers = async () => {
  const requestId = ++developersRequest
  loading.value = true
  try {
    const [pending, approved] = await Promise.allSettled([listPendingDevelopersAPI(), listApprovedDevelopersAPI()])
    if (requestId !== developersRequest) return
    pendingDevs.value = pending.status === 'fulfilled' ? pending.value.data ?? [] : []
    approvedDevs.value = approved.status === 'fulfilled' ? approved.value.data ?? [] : []
    if (pending.status === 'rejected') console.error('[loadPendingDevelopers]', pending.reason)
    if (approved.status === 'rejected') console.error('[loadApprovedDevelopers]', approved.reason)
    if (pending.status === 'rejected' || approved.status === 'rejected') ElMessage.error(t('common.loadFailed'))
  } finally {
    if (requestId === developersRequest) loading.value = false
  }
}

const approveDev = (id: string) => runPromptAction(
  'Reviewer name:',
  'Approve Developer',
  value => approveDeveloperAPI(id, value),
  loadDevelopers,
  'Approved'
)

const rejectDev = (id: string) => runPromptAction(
  'Reason:',
  'Reject Developer',
  value => rejectDeveloperAPI(id, 'admin', value),
  loadDevelopers,
  'Rejected'
)

const suspendDev = (id: string) => runPromptAction(
  'Reason:',
  'Suspend Developer',
  value => suspendDeveloperAPI(id, value),
  loadDevelopers,
  'Suspended'
)

const selectedDevId = ref('')
const apiKeys = ref<ApiKey[]>([])
let apiKeysRequest = 0
const loadApiKeys = async (devId: string) => {
  selectedDevId.value = devId
  apiKeys.value = []
  const requestId = ++apiKeysRequest
  if (!devId) return
  try {
    const res = await listDeveloperApiKeysAPI(devId)
    if (requestId === apiKeysRequest && selectedDevId.value === devId) apiKeys.value = res.data ?? []
  } catch (error: unknown) {
    if (requestId !== apiKeysRequest || selectedDevId.value !== devId) return
    console.error('[loadApiKeys]', error)
    ElMessage.error(t('common.loadFailed'))
  }
}

const keyDialog = ref(false)
const keyForm = ref({ developerId: '', keyName: '', scopes: '' })
const createKey = async () => {
  try {
    await createApiKeyAPI(keyForm.value.developerId, { keyName: keyForm.value.keyName, scopes: keyForm.value.scopes.split(',').map(scope => scope.trim()).filter(Boolean) })
    ElMessage.success('Key created')
    keyDialog.value = false
    await loadApiKeys(keyForm.value.developerId)
  } catch (error: unknown) {
    console.error('[createKey]', error)
    ElMessage.error(getErrorMessage(error, t('message.operationFailed')))
  }
}

const pendingSubs = ref<Subscription[]>([])
const activeSubs = ref<Subscription[]>([])
let subscriptionsRequest = 0
const loadSubscriptions = async () => {
  const requestId = ++subscriptionsRequest
  pendingSubs.value = []
  activeSubs.value = []
  const [pending, active] = await Promise.allSettled([listPendingSubscriptionsAPI(), listActiveSubscriptionsAPI()])
  if (requestId !== subscriptionsRequest) return
  pendingSubs.value = pending.status === 'fulfilled' ? pending.value.data ?? [] : []
  activeSubs.value = active.status === 'fulfilled' ? active.value.data ?? [] : []
  if (pending.status === 'rejected') console.error('[loadPendingSubscriptions]', pending.reason)
  if (active.status === 'rejected') console.error('[loadActiveSubscriptions]', active.reason)
  if (pending.status === 'rejected' || active.status === 'rejected') ElMessage.error(t('common.loadFailed'))
}

const approveSub = (id: string) => runPromptAction(
  'Reviewer:',
  'Approve',
  value => approveSubscriptionAPI(id, value),
  loadSubscriptions,
  'Approved'
)

const rejectSub = (id: string) => runPromptAction(
  'Reason:',
  'Reject',
  value => rejectSubscriptionAPI(id, 'admin', value),
  loadSubscriptions,
  'Rejected'
)

const selectedOAuthDevId = ref('')
const oauthApps = ref<OAuthApp[]>([])
let oauthAppsRequest = 0
const loadOAuthApps = async (devId: string) => {
  selectedOAuthDevId.value = devId
  oauthApps.value = []
  const requestId = ++oauthAppsRequest
  if (!devId) return
  try {
    const res = await listDeveloperOAuthAppsAPI(devId)
    if (requestId === oauthAppsRequest && selectedOAuthDevId.value === devId) oauthApps.value = res.data ?? []
  } catch (error: unknown) {
    if (requestId !== oauthAppsRequest || selectedOAuthDevId.value !== devId) return
    console.error('[loadOAuthApps]', error)
    ElMessage.error(t('common.loadFailed'))
  }
}

const oauthDialog = ref(false)
const oauthForm = ref({ developerId: '', appName: '', redirectUris: '' })
const createOAuth = async () => {
  try {
    await createOAuthAppAPI(oauthForm.value.developerId, { appName: oauthForm.value.appName, redirectUris: oauthForm.value.redirectUris.split(',').map(uri => uri.trim()).filter(Boolean) })
    ElMessage.success('OAuth app created')
    oauthDialog.value = false
    await loadOAuthApps(oauthForm.value.developerId)
  } catch (error: unknown) {
    console.error('[createOAuth]', error)
    ElMessage.error(getErrorMessage(error, t('message.operationFailed')))
  }
}

const currentUsage = ref<Record<string, unknown>>({})
const usageDevId = ref('')
let usageRequest = 0
const loadUsage = async (devId: string) => {
  usageDevId.value = devId
  currentUsage.value = {}
  const requestId = ++usageRequest
  if (!devId) return
  try {
    const res = await getCurrentUsageAPI(devId)
    if (requestId === usageRequest && usageDevId.value === devId) currentUsage.value = res.data ?? {}
  } catch (error: unknown) {
    if (requestId !== usageRequest || usageDevId.value !== devId) return
    console.error('[loadUsage]', error)
    ElMessage.error(t('common.loadFailed'))
  }
}

const docsOpenApi = ref<Record<string, unknown>>({})
const sdkSamples = ref<Record<string, string>>({})
let docsRequest = 0
const loadDocs = async () => {
  const requestId = ++docsRequest
  const [docs, samples] = await Promise.allSettled([getDocsOpenAPIAPI(), getSDKSamplesAPI()])
  if (requestId !== docsRequest) return
  docsOpenApi.value = docs.status === 'fulfilled' ? docs.value.data ?? {} : {}
  sdkSamples.value = samples.status === 'fulfilled' ? samples.value.data ?? {} : {}
  if (docs.status === 'rejected') console.error('[loadOpenApiDocs]', docs.reason)
  if (samples.status === 'rejected') console.error('[loadSdkSamples]', samples.reason)
  if (docs.status === 'rejected' || samples.status === 'rejected') ElMessage.error(t('common.loadFailed'))
}

const refreshAll = async () => {
  await Promise.all([loadDevelopers(), loadSubscriptions(), loadDocs()])
}

const statusTag = (s?: string): TagType => {
  const m: Record<string, TagType> = { PENDING: 'info', APPROVED: 'success', REJECTED: 'danger', ACTIVE: 'success', SUSPENDED: 'warning', INACTIVE: 'info', CANCELLED: 'info' }
  return m[s || ''] || 'info'
}

onMounted(refreshAll)
</script>

<template>
  <div class="dp-container">
    <div class="toolbar">
      <el-button :icon="Refresh" @click="refreshAll">Refresh</el-button>
    </div>

    <el-tabs v-model="activeTab" type="border-card">

      <el-tab-pane label="Developers" name="developers">
        <el-tabs>
          <el-tab-pane label="Pending Approval" name="pending">
            <el-table :data="pendingDevs" border stripe v-loading="loading">
              <el-table-column prop="developerId" label="ID" width="160" />
              <el-table-column prop="email" label="Email" min-width="180" />
              <el-table-column prop="companyName" label="Company" min-width="150" />
              <el-table-column prop="contactName" label="Contact" width="120" />
              <el-table-column prop="status" label="Status" width="100"><template #default="{ row }"><el-tag :type="statusTag(row.status)" size="small">{{ row.status }}</el-tag></template></el-table-column>
              <el-table-column prop="createdAt" label="Registered" width="170" />
              <el-table-column label="Actions" width="180" fixed="right">
                <template #default="{ row }">
                  <el-button link type="success" size="small" @click="approveDev(row.developerId)">Approve</el-button>
                  <el-button link type="danger" size="small" @click="rejectDev(row.developerId)">Reject</el-button>
                </template>
              </el-table-column>
            </el-table>
          </el-tab-pane>
          <el-tab-pane label="Approved" name="approved">
            <el-table :data="approvedDevs" border stripe>
              <el-table-column prop="developerId" label="ID" width="160" />
              <el-table-column prop="email" label="Email" min-width="180" />
              <el-table-column prop="companyName" label="Company" min-width="150" />
              <el-table-column prop="plan" label="Plan" width="100" />
              <el-table-column prop="status" label="Status" width="100"><template #default="{ row }"><el-tag :type="statusTag(row.status)" size="small">{{ row.status }}</el-tag></template></el-table-column>
              <el-table-column label="Actions" width="140">
                <template #default="{ row }">
                  <el-button v-if="row.status === 'APPROVED'" link type="warning" size="small" @click="suspendDev(row.developerId)">Suspend</el-button>
                  <el-button v-if="row.status === 'SUSPENDED'" link type="success" size="small" @click="runPortalAction(() => reactivateDeveloperAPI(row.developerId), loadDevelopers, 'Reactivated')">Reactivate</el-button>
                  <el-button link type="primary" size="small" @click="loadApiKeys(row.developerId); activeTab = 'api-keys'">Keys</el-button>
                </template>
              </el-table-column>
            </el-table>
          </el-tab-pane>
        </el-tabs>
      </el-tab-pane>

      <el-tab-pane label="API Keys" name="api-keys">
        <div class="section-toolbar">
          <el-select v-model="selectedDevId" placeholder="Select developer" @change="loadApiKeys" style="width:220px; margin-right:8px">
            <el-option v-for="d in approvedDevs" :key="d.developerId" :label="d.email" :value="d.developerId" />
          </el-select>
          <el-button v-if="selectedDevId" type="primary" @click="keyForm.developerId = selectedDevId; keyDialog = true">Create Key</el-button>
        </div>
        <el-table :data="apiKeys" border stripe>
          <el-table-column prop="keyId" label="Key ID" width="180" />
          <el-table-column prop="keyName" label="Name" min-width="150" />
          <el-table-column prop="status" label="Status" width="90"><template #default="{ row }"><el-tag :type="statusTag(row.status)" size="small">{{ row.status }}</el-tag></template></el-table-column>
          <el-table-column prop="createdAt" label="Created" width="170" />
          <el-table-column prop="expiresAt" label="Expires" width="170" />
          <el-table-column label="Actions" width="240" fixed="right">
            <template #default="{ row }">
              <el-button v-if="row.status === 'ACTIVE'" link type="warning" size="small" @click="runPortalAction(() => disableApiKeyAPI(row.keyId), () => loadApiKeys(selectedDevId), 'Disabled')">Disable</el-button>
              <el-button v-if="row.status === 'INACTIVE'" link type="success" size="small" @click="runPortalAction(() => enableApiKeyAPI(row.keyId), () => loadApiKeys(selectedDevId), 'Enabled')">Enable</el-button>
              <el-button link type="danger" size="small" @click="runPortalAction(() => revokeApiKeyAPI(row.keyId), () => loadApiKeys(selectedDevId), 'Revoked')">Revoke</el-button>
            </template>
          </el-table-column>
        </el-table>
      </el-tab-pane>

      <el-tab-pane label="Subscriptions" name="subscriptions">
        <el-tabs>
          <el-tab-pane label="Pending" name="sub-pending">
            <el-table :data="pendingSubs" border stripe>
              <el-table-column prop="subscriptionId" label="ID" width="160" />
              <el-table-column prop="developerId" label="Developer" width="160" />
              <el-table-column prop="apiName" label="API" min-width="150" />
              <el-table-column prop="tier" label="Tier" width="80" />
              <el-table-column prop="status" label="Status" width="90"><template #default="{ row }"><el-tag :type="statusTag(row.status)" size="small">{{ row.status }}</el-tag></template></el-table-column>
              <el-table-column label="Actions" width="160">
                <template #default="{ row }">
                  <el-button link type="success" size="small" @click="approveSub(row.subscriptionId)">Approve</el-button>
                  <el-button link type="danger" size="small" @click="rejectSub(row.subscriptionId)">Reject</el-button>
                </template>
              </el-table-column>
            </el-table>
          </el-tab-pane>
          <el-tab-pane label="Active" name="sub-active">
            <el-table :data="activeSubs" border stripe>
              <el-table-column prop="subscriptionId" label="ID" width="160" />
              <el-table-column prop="developerId" label="Developer" width="160" />
              <el-table-column prop="apiName" label="API" min-width="150" />
              <el-table-column prop="tier" label="Tier" width="80" />
              <el-table-column prop="status" label="Status" width="90"><template #default="{ row }"><el-tag type="success" size="small">{{ row.status }}</el-tag></template></el-table-column>
              <el-table-column label="Actions" width="100">
                <template #default="{ row }">
                  <el-button link type="warning" size="small" @click="runPortalAction(() => cancelSubscriptionAPI(row.subscriptionId), loadSubscriptions, 'Cancelled')">Cancel</el-button>
                </template>
              </el-table-column>
            </el-table>
          </el-tab-pane>
        </el-tabs>
      </el-tab-pane>

      <el-tab-pane label="OAuth Apps" name="oauth">
        <div class="section-toolbar">
          <el-select v-model="selectedOAuthDevId" placeholder="Select developer" @change="loadOAuthApps" style="width:220px; margin-right:8px">
            <el-option v-for="d in approvedDevs" :key="d.developerId" :label="d.email" :value="d.developerId" />
          </el-select>
          <el-button v-if="selectedOAuthDevId" type="primary" @click="oauthForm.developerId = selectedOAuthDevId; oauthDialog = true">Create App</el-button>
        </div>
        <el-table :data="oauthApps" border stripe>
          <el-table-column prop="clientId" label="Client ID" width="180" />
          <el-table-column prop="appName" label="App Name" min-width="160" />
          <el-table-column prop="redirectUris" label="Redirect URIs" min-width="200" show-overflow-tooltip />
          <el-table-column prop="status" label="Status" width="90"><template #default="{ row }"><el-tag :type="statusTag(row.status)" size="small">{{ row.status }}</el-tag></template></el-table-column>
          <el-table-column label="Actions" width="200">
            <template #default="{ row }">
              <el-button v-if="row.status === 'ACTIVE'" link type="warning" size="small" @click="runPortalAction(() => disableOAuthAppAPI(row.clientId), () => loadOAuthApps(selectedOAuthDevId), 'Disabled')">Disable</el-button>
              <el-button v-if="row.status === 'INACTIVE'" link type="success" size="small" @click="runPortalAction(() => enableOAuthAppAPI(row.clientId), () => loadOAuthApps(selectedOAuthDevId), 'Enabled')">Enable</el-button>
              <el-button link type="danger" size="small" @click="runPortalAction(() => deleteOAuthAppAPI(row.clientId), () => loadOAuthApps(selectedOAuthDevId), 'Deleted')">Delete</el-button>
            </template>
          </el-table-column>
        </el-table>
      </el-tab-pane>

      <el-tab-pane label="Usage Stats" name="usage">
        <div class="section-toolbar">
          <el-select v-model="usageDevId" placeholder="Select developer" @change="loadUsage" style="width:220px">
            <el-option v-for="d in approvedDevs" :key="d.developerId" :label="d.email" :value="d.developerId" />
          </el-select>
        </div>
        <el-descriptions v-if="usageDevId && Object.keys(currentUsage).length" border :column="2">
          <el-descriptions-item v-for="(v, k) in currentUsage" :key="k" :label="k">{{ v }}</el-descriptions-item>
        </el-descriptions>
        <el-empty v-else-if="usageDevId && !Object.keys(currentUsage).length" description="No usage data" />
        <el-empty v-else description="Select a developer to view usage" />
      </el-tab-pane>

      <el-tab-pane label="Documentation" name="docs">
        <el-descriptions border :column="1">
          <el-descriptions-item label="OpenAPI Spec">{{ docsOpenApi.openapi || 'Not loaded' }}</el-descriptions-item>
          <el-descriptions-item label="Info Title">{{ docsOpenApi.info?.title || '-' }}</el-descriptions-item>
          <el-descriptions-item label="Info Version">{{ docsOpenApi.info?.version || '-' }}</el-descriptions-item>
        </el-descriptions>
        <h4 style="margin:16px 0 8px">SDK Samples</h4>
        <el-descriptions border :column="1">
          <el-descriptions-item v-for="(v, k) in sdkSamples" :key="k" :label="k">{{ v }}</el-descriptions-item>
        </el-descriptions>
        <el-empty v-if="!Object.keys(sdkSamples).length" description="No SDK samples available" />
      </el-tab-pane>
    </el-tabs>

    <el-dialog v-model="keyDialog" title="Create API Key" width="400px">
      <el-form :model="keyForm" label-width="110px">
        <el-form-item label="Key Name"><el-input v-model="keyForm.keyName" /></el-form-item>
        <el-form-item label="Scopes"><el-input v-model="keyForm.scopes" placeholder="read,write" /></el-form-item>
      </el-form>
      <template #footer>
        <el-button @click="keyDialog = false">Cancel</el-button>
        <el-button type="primary" @click="createKey">Create</el-button>
      </template>
    </el-dialog>

    <el-dialog v-model="oauthDialog" title="Create OAuth App" width="450px">
      <el-form :model="oauthForm" label-width="120px">
        <el-form-item label="App Name"><el-input v-model="oauthForm.appName" /></el-form-item>
        <el-form-item label="Redirect URIs"><el-input v-model="oauthForm.redirectUris" placeholder="https://example.com/callback" /></el-form-item>
      </el-form>
      <template #footer>
        <el-button @click="oauthDialog = false">Cancel</el-button>
        <el-button type="primary" @click="createOAuth">Create</el-button>
      </template>
    </el-dialog>
  </div>
</template>

<style scoped>
.dp-container { padding: 20px; }
.toolbar { margin-bottom: 16px; }
.section-toolbar { margin-bottom: 12px; }
</style>

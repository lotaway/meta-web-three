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

const approveDev = (id: string) => runPortalAction(
  () => approveDeveloperAPI(id),
  loadDevelopers,
  t('developerPortal.approvedMessage')
)

const rejectDev = (id: string) => runPromptAction(
  t('developerPortal.reason'),
  t('developerPortal.rejectDeveloper'),
  value => rejectDeveloperAPI(id, value),
  loadDevelopers,
  t('developerPortal.rejectedMessage')
)

const suspendDev = (id: string) => runPromptAction(
  t('developerPortal.reason'),
  t('developerPortal.suspendDeveloper'),
  value => suspendDeveloperAPI(id, value),
  loadDevelopers,
  t('developerPortal.suspendedMessage')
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
    ElMessage.success(t('developerPortal.keyCreated'))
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

const approveSub = (id: string) => runPortalAction(
  () => approveSubscriptionAPI(id),
  loadSubscriptions,
  t('developerPortal.approvedMessage')
)

const rejectSub = (id: string) => runPromptAction(
  t('developerPortal.reason'),
  t('developerPortal.rejectSubscription'),
  value => rejectSubscriptionAPI(id, value),
  loadSubscriptions,
  t('developerPortal.rejectedMessage')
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
    ElMessage.success(t('developerPortal.oauthAppCreated'))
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

const statusLabel = (status: string) => {
  const key = status.toLowerCase()
  const translationKey = `developerPortal.statusLabel.${key}`
  const translated = t(translationKey)
  return translated === translationKey ? status : translated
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
      <el-button :icon="Refresh" @click="refreshAll">{{ t('developerPortal.refresh') }}</el-button>
    </div>

    <el-tabs v-model="activeTab" type="border-card">

      <el-tab-pane :label="t('developerPortal.developers')" name="developers">
        <el-tabs>
          <el-tab-pane :label="t('developerPortal.pendingApproval')" name="pending">
            <el-table :data="pendingDevs" border stripe v-loading="loading">
              <el-table-column prop="developerId"  :label="t('developerPortal.id')" width="160" />
              <el-table-column prop="email"  :label="t('developerPortal.email')" min-width="180" />
              <el-table-column prop="companyName"  :label="t('developerPortal.company')" min-width="150" />
              <el-table-column prop="contactName"  :label="t('developerPortal.contact')" width="120" />
              <el-table-column prop="status"  :label="t('developerPortal.status')" width="100"><template #default="{ row }"><el-tag :type="statusTag(row.status)" size="small">{{ statusLabel(row.status) }}</el-tag></template></el-table-column>
              <el-table-column prop="createdAt"  :label="t('developerPortal.registered')" width="170" />
              <el-table-column  :label="t('developerPortal.actions')" width="180" fixed="right">
                <template #default="{ row }">
                  <el-button link type="success" size="small" @click="approveDev(row.developerId)">{{ t('developerPortal.approve') }}</el-button>
                  <el-button link type="danger" size="small" @click="rejectDev(row.developerId)">{{ t('developerPortal.reject') }}</el-button>
                </template>
              </el-table-column>
            </el-table>
          </el-tab-pane>
          <el-tab-pane :label="t('developerPortal.approved')" name="approved">
            <el-table :data="approvedDevs" border stripe>
              <el-table-column prop="developerId"  :label="t('developerPortal.id')" width="160" />
              <el-table-column prop="email"  :label="t('developerPortal.email')" min-width="180" />
              <el-table-column prop="companyName"  :label="t('developerPortal.company')" min-width="150" />
              <el-table-column prop="plan"  :label="t('developerPortal.plan')" width="100" />
              <el-table-column prop="status"  :label="t('developerPortal.status')" width="100"><template #default="{ row }"><el-tag :type="statusTag(row.status)" size="small">{{ statusLabel(row.status) }}</el-tag></template></el-table-column>
              <el-table-column  :label="t('developerPortal.actions')" width="140">
                <template #default="{ row }">
                  <el-button v-if="row.status === 'APPROVED'" link type="warning" size="small" @click="suspendDev(row.developerId)">{{ t('developerPortal.suspend') }}</el-button>
                  <el-button v-if="row.status === 'SUSPENDED'" link type="success" size="small" @click="runPortalAction(() => reactivateDeveloperAPI(row.developerId), loadDevelopers, t('developerPortal.reactivate'))">{{ t('developerPortal.reactivate') }}</el-button>
                  <el-button link type="primary" size="small" @click="loadApiKeys(row.developerId); activeTab = 'api-keys'">{{ t('developerPortal.keys') }}</el-button>
                </template>
              </el-table-column>
            </el-table>
          </el-tab-pane>
        </el-tabs>
      </el-tab-pane>

      <el-tab-pane :label="t('developerPortal.apiKeys')" name="api-keys">
        <div class="section-toolbar">
          <el-select v-model="selectedDevId"  :placeholder="t('developerPortal.selectDeveloper')" @change="loadApiKeys" class="developer-select">
            <el-option v-for="d in approvedDevs" :key="d.developerId" :label="d.email" :value="d.developerId" />
          </el-select>
          <el-button v-if="selectedDevId" type="primary" @click="keyForm.developerId = selectedDevId; keyDialog = true">{{ t('developerPortal.createKey') }}</el-button>
        </div>
        <el-table :data="apiKeys" border stripe>
          <el-table-column prop="keyId"  :label="t('developerPortal.keyId')" width="180" />
          <el-table-column prop="keyName"  :label="t('developerPortal.name')" min-width="150" />
          <el-table-column prop="status"  :label="t('developerPortal.status')" width="90"><template #default="{ row }"><el-tag :type="statusTag(row.status)" size="small">{{ statusLabel(row.status) }}</el-tag></template></el-table-column>
          <el-table-column prop="createdAt"  :label="t('developerPortal.created')" width="170" />
          <el-table-column prop="expiresAt"  :label="t('developerPortal.expires')" width="170" />
          <el-table-column  :label="t('developerPortal.actions')" width="240" fixed="right">
            <template #default="{ row }">
              <el-button v-if="row.status === 'ACTIVE'" link type="warning" size="small" @click="runPortalAction(() => disableApiKeyAPI(row.keyId), () => loadApiKeys(selectedDevId), t('developerPortal.disabled'))">{{ t('developerPortal.disable') }}</el-button>
              <el-button v-if="row.status === 'INACTIVE'" link type="success" size="small" @click="runPortalAction(() => enableApiKeyAPI(row.keyId), () => loadApiKeys(selectedDevId), t('developerPortal.enabled'))">{{ t('developerPortal.enable') }}</el-button>
              <el-button link type="danger" size="small" @click="runPortalAction(() => revokeApiKeyAPI(row.keyId), () => loadApiKeys(selectedDevId), t('developerPortal.revoked'))">{{ t('developerPortal.revoke') }}</el-button>
            </template>
          </el-table-column>
        </el-table>
      </el-tab-pane>

      <el-tab-pane :label="t('developerPortal.subscriptions')" name="subscriptions">
        <el-tabs>
          <el-tab-pane :label="t('developerPortal.pending')" name="sub-pending">
            <el-table :data="pendingSubs" border stripe>
              <el-table-column prop="subscriptionId"  :label="t('developerPortal.id')" width="160" />
              <el-table-column prop="developerId"  :label="t('developerPortal.developer')" width="160" />
              <el-table-column prop="apiName"  :label="t('developerPortal.api')" min-width="150" />
              <el-table-column prop="tier"  :label="t('developerPortal.tier')" width="80" />
              <el-table-column prop="status"  :label="t('developerPortal.status')" width="90"><template #default="{ row }"><el-tag :type="statusTag(row.status)" size="small">{{ statusLabel(row.status) }}</el-tag></template></el-table-column>
              <el-table-column  :label="t('developerPortal.actions')" width="160">
                <template #default="{ row }">
                  <el-button link type="success" size="small" @click="approveSub(row.subscriptionId)">{{ t('developerPortal.approve') }}</el-button>
                  <el-button link type="danger" size="small" @click="rejectSub(row.subscriptionId)">{{ t('developerPortal.reject') }}</el-button>
                </template>
              </el-table-column>
            </el-table>
          </el-tab-pane>
          <el-tab-pane :label="t('developerPortal.active')" name="sub-active">
            <el-table :data="activeSubs" border stripe>
              <el-table-column prop="subscriptionId"  :label="t('developerPortal.id')" width="160" />
              <el-table-column prop="developerId"  :label="t('developerPortal.developer')" width="160" />
              <el-table-column prop="apiName"  :label="t('developerPortal.api')" min-width="150" />
              <el-table-column prop="tier"  :label="t('developerPortal.tier')" width="80" />
              <el-table-column prop="status"  :label="t('developerPortal.status')" width="90"><template #default="{ row }"><el-tag type="success" size="small">{{ statusLabel(row.status) }}</el-tag></template></el-table-column>
              <el-table-column  :label="t('developerPortal.actions')" width="100">
                <template #default="{ row }">
                  <el-button link type="warning" size="small" @click="runPortalAction(() => cancelSubscriptionAPI(row.subscriptionId), loadSubscriptions, t('developerPortal.cancelled'))">{{ t('developerPortal.cancel') }}</el-button>
                </template>
              </el-table-column>
            </el-table>
          </el-tab-pane>
        </el-tabs>
      </el-tab-pane>

      <el-tab-pane :label="t('developerPortal.oauthApps')" name="oauth">
        <div class="section-toolbar">
          <el-select v-model="selectedOAuthDevId"  :placeholder="t('developerPortal.selectDeveloper')" @change="loadOAuthApps" class="developer-select">
            <el-option v-for="d in approvedDevs" :key="d.developerId" :label="d.email" :value="d.developerId" />
          </el-select>
          <el-button v-if="selectedOAuthDevId" type="primary" @click="oauthForm.developerId = selectedOAuthDevId; oauthDialog = true">{{ t('developerPortal.createApp') }}</el-button>
        </div>
        <el-table :data="oauthApps" border stripe>
          <el-table-column prop="clientId"  :label="t('developerPortal.clientId')" width="180" />
          <el-table-column prop="appName"  :label="t('developerPortal.appName')" min-width="160" />
          <el-table-column prop="redirectUris"  :label="t('developerPortal.redirectUris')" min-width="200" show-overflow-tooltip />
          <el-table-column prop="status"  :label="t('developerPortal.status')" width="90"><template #default="{ row }"><el-tag :type="statusTag(row.status)" size="small">{{ statusLabel(row.status) }}</el-tag></template></el-table-column>
          <el-table-column  :label="t('developerPortal.actions')" width="200">
            <template #default="{ row }">
              <el-button v-if="row.status === 'ACTIVE'" link type="warning" size="small" @click="runPortalAction(() => disableOAuthAppAPI(row.clientId), () => loadOAuthApps(selectedOAuthDevId), t('developerPortal.disabled'))">{{ t('developerPortal.disable') }}</el-button>
              <el-button v-if="row.status === 'INACTIVE'" link type="success" size="small" @click="runPortalAction(() => enableOAuthAppAPI(row.clientId), () => loadOAuthApps(selectedOAuthDevId), t('developerPortal.enabled'))">{{ t('developerPortal.enable') }}</el-button>
              <el-button link type="danger" size="small" @click="runPortalAction(() => deleteOAuthAppAPI(row.clientId), () => loadOAuthApps(selectedOAuthDevId), t('developerPortal.deleted'))">{{ t('developerPortal.delete') }}</el-button>
            </template>
          </el-table-column>
        </el-table>
      </el-tab-pane>

      <el-tab-pane :label="t('developerPortal.usageStats')" name="usage">
        <div class="section-toolbar">
          <el-select v-model="usageDevId"  :placeholder="t('developerPortal.selectDeveloper')" @change="loadUsage" class="developer-select">
            <el-option v-for="d in approvedDevs" :key="d.developerId" :label="d.email" :value="d.developerId" />
          </el-select>
        </div>
        <el-descriptions v-if="usageDevId && Object.keys(currentUsage).length" border :column="2">
          <el-descriptions-item v-for="(v, k) in currentUsage" :key="k" :label="k">{{ v }}</el-descriptions-item>
        </el-descriptions>
        <el-empty v-else-if="usageDevId && !Object.keys(currentUsage).length"  :description="t('developerPortal.noUsageData')" />
        <el-empty v-else  :description="t('developerPortal.selectDeveloperUsage')" />
      </el-tab-pane>

      <el-tab-pane :label="t('developerPortal.documentation')" name="docs">
        <el-descriptions border :column="1">
          <el-descriptions-item  :label="t('developerPortal.openApiSpec')">{{ docsOpenApi.openapi || t('developerPortal.notLoaded') }}</el-descriptions-item>
          <el-descriptions-item  :label="t('developerPortal.infoTitle')">{{ docsOpenApi.info?.title || '-' }}</el-descriptions-item>
          <el-descriptions-item  :label="t('developerPortal.infoVersion')">{{ docsOpenApi.info?.version || '-' }}</el-descriptions-item>
        </el-descriptions>
        <h4 style="margin:16px 0 8px">{{ t('developerPortal.sdkSamples') }}</h4>
        <el-descriptions border :column="1">
          <el-descriptions-item v-for="(v, k) in sdkSamples" :key="k" :label="k">{{ v }}</el-descriptions-item>
        </el-descriptions>
        <el-empty v-if="!Object.keys(sdkSamples).length"  :description="t('developerPortal.noSdkSamples')" />
      </el-tab-pane>
    </el-tabs>

    <el-dialog class="responsive-dialog" v-model="keyDialog"  :title="t('developerPortal.createApiKey')" width="min(400px, calc(100vw - 32px))">
      <el-form :model="keyForm" label-width="110px">
        <el-form-item  :label="t('developerPortal.keyName')"><el-input v-model="keyForm.keyName" /></el-form-item>
        <el-form-item  :label="t('developerPortal.scopes')"><el-input v-model="keyForm.scopes"  :placeholder="t('developerPortal.scopesPlaceholder')" /></el-form-item>
      </el-form>
      <template #footer>
        <el-button @click="keyDialog = false">{{ t('developerPortal.cancel') }}</el-button>
        <el-button type="primary" @click="createKey">{{ t('developerPortal.create') }}</el-button>
      </template>
    </el-dialog>

    <el-dialog class="responsive-dialog" v-model="oauthDialog"  :title="t('developerPortal.createOAuthApp')" width="min(450px, calc(100vw - 32px))">
      <el-form :model="oauthForm" label-width="120px">
        <el-form-item  :label="t('developerPortal.appName')"><el-input v-model="oauthForm.appName" /></el-form-item>
        <el-form-item  :label="t('developerPortal.redirectUris')"><el-input v-model="oauthForm.redirectUris"  :placeholder="t('developerPortal.redirectUrisPlaceholder')" /></el-form-item>
      </el-form>
      <template #footer>
        <el-button @click="oauthDialog = false">{{ t('developerPortal.cancel') }}</el-button>
        <el-button type="primary" @click="createOAuth">{{ t('developerPortal.create') }}</el-button>
      </template>
    </el-dialog>
  </div>
</template>

<style scoped>
.dp-container { padding: 20px; }
.toolbar { margin-bottom: 16px; }
.section-toolbar {
  margin-bottom: 12px;
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  gap: 8px;
}

.developer-select {
  width: 220px;
  max-width: 100%;
}

@media (max-width: 768px) {
  .dp-container {
    padding: 12px;
  }

  .section-toolbar {
    align-items: stretch;
  }

  .developer-select {
    width: 100%;
  }
}
@media (max-width: 768px) {
  :deep(.responsive-dialog .el-form-item) {
    display: flex;
    flex-direction: column;
    align-items: stretch;
  }

  :deep(.responsive-dialog .el-form-item__label) {
    width: 100% !important;
    text-align: left;
  }

  :deep(.responsive-dialog .el-form-item__content) {
    width: 100%;
    margin-left: 0 !important;
  }

  :deep(.responsive-dialog .el-input),
  :deep(.responsive-dialog .el-select),
  :deep(.responsive-dialog .el-input-number) {
    max-width: 100%;
  }
}
</style>

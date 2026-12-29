<script setup lang="ts">
import { computed, ref, onMounted, onBeforeUnmount } from 'vue'
import { ElMessage, ElMessageBox } from 'element-plus'
import { Refresh, MagicStick } from '@element-plus/icons-vue'
import {
  listAiShoppingConfigsAPI,
  saveAiShoppingConfigAPI,
  deleteAiShoppingConfigAPI,
  rebuildAiShoppingIndexAPI,
  getAiShoppingIndexStatusAPI,
  testAiProviderAPI,
  getAiShoppingLogsAPI,
  type AiShoppingConfig,
  type AiSearchLog,
  type AiIndexStatus,
} from '@/apis/aiShopping'
import { useI18n } from 'vue-i18n'

const { t } = useI18n()

const activeTab = ref('config')
const loading = ref(false)

const configs = ref<AiShoppingConfig[]>([])
let disposed = false
let configRequestId = 0
let indexStatusRequestId = 0
let logsRequestId = 0
let indexRefreshTimer: ReturnType<typeof setTimeout> | undefined
const configForm = ref({ configKey: '', configValue: '', description: '' })

const ENABLED_KEY = 'ai-shopping.enabled'
const aiEnabled = ref(false)

const loadConfigs = async () => {
  const requestId = ++configRequestId
  try {
    const res = await listAiShoppingConfigsAPI()
    if (disposed || requestId !== configRequestId) return
    configs.value = res.data ?? []
    const enabledRow = configs.value.find((config) => config.configKey === ENABLED_KEY)
    aiEnabled.value = enabledRow?.configValue === 'true'
  } catch (error: unknown) {
    if (disposed || requestId !== configRequestId) return
    console.error('Failed to load AI shopping configuration:', error)
    ElMessage.error(t('aiShopping.loadConfigFailed'))
  }
}

const toggleAiEnabled = async (value: boolean) => {
  try {
    if (value) {
      await saveAiShoppingConfigAPI({ configKey: ENABLED_KEY, configValue: 'true', description: t('aiShopping.globalEnableDescription') })
    } else {
      const row = configs.value.find((c) => c.configKey === ENABLED_KEY)
      if (row) {
        await deleteAiShoppingConfigAPI(row.configKey)
      }
    }
    ElMessage.success(value ? t('aiShopping.enabled') : t('aiShopping.disabled'))
    await loadConfigs()
  } catch (error: unknown) {
    console.error('Failed to toggle AI shopping:', error)
    aiEnabled.value = !value
    ElMessage.error(t('aiShopping.toggleFailed'))
  }
}

const saveConfig = async () => {
  if (!configForm.value.configKey.trim()) {
    ElMessage.warning(t('aiShopping.enterConfigKey'))
    return
  }
  try {
    await saveAiShoppingConfigAPI(configForm.value)
    ElMessage.success(t('aiShopping.configSaved'))
    configForm.value = { configKey: '', configValue: '', description: '' }
    await loadConfigs()
  } catch (error: unknown) {
    console.error('Failed to save AI shopping configuration:', error)
    ElMessage.error(t('aiShopping.saveConfigFailed'))
  }
}

const removeConfig = async (row: AiShoppingConfig) => {
  try {
    await ElMessageBox.confirm(t('aiShopping.confirmDeleteConfig', { key: row.configKey }), t('dialog.title'), { type: 'warning' })
    await deleteAiShoppingConfigAPI(row.configKey)
    ElMessage.success(t('aiShopping.configDeleted'))
    await loadConfigs()
  } catch (error: unknown) {
    if (error === 'cancel' || error === 'close') return
    console.error('Failed to delete AI shopping configuration:', error)
    ElMessage.error(t('aiShopping.deleteConfigFailed'))
  }
}

const suggestKey = (example: string) => {
  configForm.value.configKey = example
}

const indexStatus = ref<AiIndexStatus | null>(null)
const indexLoading = ref(false)

const loadIndexStatus = async () => {
  const requestId = ++indexStatusRequestId
  try {
    const res = await getAiShoppingIndexStatusAPI()
    if (disposed || requestId !== indexStatusRequestId) return
    indexStatus.value = res.data ?? null
  } catch (error: unknown) {
    if (disposed || requestId !== indexStatusRequestId) return
    console.error('Failed to load AI shopping index status:', error)
    ElMessage.error(t('aiShopping.loadIndexStatusFailed'))
  }
}

const rebuildIndex = async (type: string) => {
  indexLoading.value = true
  try {
    const res = await rebuildAiShoppingIndexAPI(type)
    ElMessage.success(t('aiShopping.indexRebuildStarted', { type: res.data?.type }))
    if (indexRefreshTimer) clearTimeout(indexRefreshTimer)
    indexRefreshTimer = setTimeout(() => {
      indexRefreshTimer = undefined
      void loadIndexStatus()
    }, 3000)
  } catch (error: unknown) {
    console.error('Failed to rebuild AI shopping index:', error)
    ElMessage.error(t('aiShopping.rebuildIndexFailed'))
  } finally {
    indexLoading.value = false
  }
}

type AiProviderType = 'embedding' | 'image' | 'llm'
const providerTypes: AiProviderType[] = ['embedding', 'image', 'llm']
const providerTesting = ref<AiProviderType | ''>('')
const providerResults = ref<Partial<Record<AiProviderType, string>>>({})

const testProvider = async (type: AiProviderType) => {
  providerTesting.value = type
  try {
    const res = await testAiProviderAPI(type)
    const data = res.data
    if (data?.success) {
      providerResults.value[type] = t('aiShopping.providerSuccess', { time: data.responseTimeMs })
      ElMessage.success(t('aiShopping.providerConnected', { type: type }))
    } else {
      providerResults.value[type] = `${t('aiShopping.failurePrefix')}: ${data?.error || t('aiShopping.unknown')}`
      ElMessage.error(t('aiShopping.providerConnectFailed', { type: type }))
    }
  } catch (error: unknown) {
    console.error('Failed to test AI shopping provider:', error)
    providerResults.value[type] = t('aiShopping.requestFailed')
  } finally {
    providerTesting.value = ''
  }
}

const logs = ref<AiSearchLog[]>([])
const loadLogs = async () => {
  const requestId = ++logsRequestId
  try {
    const res = await getAiShoppingLogsAPI(50)
    if (disposed || requestId !== logsRequestId) return
    logs.value = res.data ?? []
  } catch (error: unknown) {
    if (disposed || requestId !== logsRequestId) return
    console.error('Failed to load AI shopping logs:', error)
    ElMessage.error(t('aiShopping.loadLogsFailed'))
  }
}

const refreshAll = async () => {
  loading.value = true
  try {
    await Promise.all([loadConfigs(), loadIndexStatus(), loadLogs()])
  } finally {
    loading.value = false
  }
}

const searchTypeLabels = computed<Record<string, string>>(() => ({
  TEXT_CORRECT: t('aiShopping.textCorrection'),
  SMART_MATCH: t('aiShopping.smartMatching'),
  IMAGE_SEARCH: t('aiShopping.imageSearch'),
  COMBINED_SEARCH: t('aiShopping.combinedSearch'),
}))

onMounted(() => {
  void loadConfigs()
  void loadIndexStatus()
  void loadLogs()
})

onBeforeUnmount(() => {
  disposed = true
  configRequestId++
  indexStatusRequestId++
  logsRequestId++
  if (indexRefreshTimer) clearTimeout(indexRefreshTimer)
})
</script>

<template>
  <div class="app-container">
    <div class="page-header">
      <div class="page-header-left">
        <h2 class="page-title">
          <el-icon><MagicStick /></el-icon>
          {{ t('aiShopping.title') }}
        </h2>
        <span class="page-subtitle">{{ t('aiShopping.subtitle') }}</span>
      </div>
      <div class="page-header-right">
        <span class="mr-8">{{ t('aiShopping.enable') }}</span>
        <el-switch v-model="aiEnabled" @change="(val: boolean | string | number) => toggleAiEnabled(!!val)" />
        <el-button type="primary" :icon="Refresh" :loading="loading" @click="refreshAll">{{ t('common.refresh') }}</el-button>
      </div>
    </div>

    <el-tabs v-model="activeTab" class="ai-tabs">

      <el-tab-pane :label="t('aiShopping.providerConfig')" name="config">
        <el-row :gutter="16">
          <el-col :xs="24" :sm="10" :span="10">
            <el-card shadow="never" class="mb-16">
              <template #header>
                <span>{{ t('aiShopping.configHint') }}</span>
              </template>
              <el-form label-width="90px">
                <el-form-item label="Key">
                  <el-input v-model="configForm.configKey"  :placeholder="t('aiShopping.configKeyPlaceholder')" />
                </el-form-item>
                <el-form-item label="Value">
                  <el-input v-model="configForm.configValue"  :placeholder="t('aiShopping.configValuePlaceholder')" />
                </el-form-item>
                <el-form-item  :label="t('aiShopping.description')">
                  <el-input v-model="configForm.description"  :placeholder="t('aiShopping.descriptionPlaceholder')" />
                </el-form-item>
                <el-form-item>
                  <el-button type="primary" @click="saveConfig">{{ t('common.save') }}</el-button>
                  <el-button
                    v-for="key in ['embedding.base-url', 'embedding.api-key', 'embedding.model', 'llm.base-url', 'llm.api-key', 'llm.model', 'image-embedding.base-url', 'image-embedding.api-key', 'image-embedding.model', 'vector.store', 'milvus.host', 'milvus.port']"
                    :key="key"
                    size="small"
                    @click="suggestKey(key)"
                  >{{ key }}</el-button>
                </el-form-item>
              </el-form>
            </el-card>
          </el-col>
          <el-col :xs="24" :sm="14" :span="14">
            <el-card shadow="never">
              <template #header>
                <span>{{ t('aiShopping.configuredItems') }}</span>
              </template>
              <el-table :data="configs" border size="small">
                <el-table-column prop="configKey" label="Key" min-width="200" />
                <el-table-column prop="configValue" label="Value" min-width="140" show-overflow-tooltip />
                <el-table-column prop="description"  :label="t('aiShopping.description')" min-width="120" show-overflow-tooltip />
                <el-table-column  :label="t('common.actions')" width="80" align="center">
                  <template #default="{ row }">
                    <el-button link type="danger" @click="removeConfig(row)">{{ t('common.delete') }}</el-button>
                  </template>
                </el-table-column>
              </el-table>
            </el-card>
          </el-col>
        </el-row>
      </el-tab-pane>

      <el-tab-pane :label="t('aiShopping.vectorIndex')" name="index">
        <el-card shadow="never" class="mb-16">
          <template #header>
            <span>{{ t('aiShopping.milvusStatus') }}</span>
          </template>
          <el-descriptions :column="2" border v-if="indexStatus">
            <el-descriptions-item :label="t('aiShopping.vectorStorage')">
              <el-tag>{{ indexStatus.vectorStore }}</el-tag>
            </el-descriptions-item>
            <el-descriptions-item :label="t('aiShopping.textCollection')">{{ indexStatus.collectionText }}</el-descriptions-item>
            <el-descriptions-item :label="t('aiShopping.imageCollection')">{{ indexStatus.collectionImage }}</el-descriptions-item>
            <el-descriptions-item :label="t('aiShopping.status')">
              <el-tag :type="String(indexStatus.status?.status || '').toLowerCase().includes('idle') ? 'success' : 'warning'">
                {{ String(indexStatus.status?.status ?? '-') }}
              </el-tag>
            </el-descriptions-item>
            <el-descriptions-item :label="t('aiShopping.productCount')" :span="2">
              {{ String(indexStatus.status?.productCount ?? '-') }}
            </el-descriptions-item>
            <el-descriptions-item :label="t('aiShopping.lastRebuilt')" :span="2">
              {{ String(indexStatus.status?.lastRebuiltAt ?? '-') }}
            </el-descriptions-item>
            <el-descriptions-item :label="t('aiShopping.errorInfo')" :span="2">
              {{ String(indexStatus.status?.error ?? '-') }}
            </el-descriptions-item>
          </el-descriptions>
          <div class="mt-16">
            <el-button type="primary" :loading="indexLoading" @click="rebuildIndex('all')">{{ t('aiShopping.rebuildAll') }}</el-button>
            <el-button :loading="indexLoading" @click="rebuildIndex('text')">{{ t('aiShopping.rebuildText') }}</el-button>
            <el-button :loading="indexLoading" @click="rebuildIndex('image')">{{ t('aiShopping.rebuildImage') }}</el-button>
          </div>
        </el-card>
      </el-tab-pane>

      <el-tab-pane :label="t('aiShopping.providerTests')" name="provider">
        <el-card shadow="never">
          <template #header>
            <span>{{ t('aiShopping.connectivityTest') }}</span>
          </template>
          <div class="provider-row">
            <el-button
              v-for="providerType in providerTypes"
              :key="providerType"
              :loading="providerTesting === providerType"
              :disabled="Boolean(providerTesting)"
              @click="testProvider(providerType)"
            >
              {{ providerType === 'embedding' ? t('aiShopping.testTextEmbedding') : providerType === 'image' ? t('aiShopping.testImageEmbedding') : t('aiShopping.testLlm') }}
            </el-button>
            <span
              v-for="providerType in ['embedding', 'image', 'llm']"
              :key="`r-${providerType}`"
              v-show="providerResults[providerType]"
              class="provider-result"
              :class="{ error: providerResults[providerType]?.startsWith(t('aiShopping.failurePrefix')) }"
            >
              [{{ providerType }}] {{ providerResults[providerType] }}
            </span>
          </div>
        </el-card>
      </el-tab-pane>

      <el-tab-pane :label="t('aiShopping.searchLogs')" name="logs">
        <el-card shadow="never">
          <template #header>
            <span>{{ t('aiShopping.recentLogs') }}</span>
          </template>
          <el-table :data="logs" border size="small">
            <el-table-column prop="id" :label="t('aiShopping.id')" width="70" />
            <el-table-column  :label="t('aiShopping.type')" width="110">
              <template #default="{ row }">
                <el-tag size="small">{{ searchTypeLabels[row.searchType] || row.searchType }}</el-tag>
              </template>
            </el-table-column>
            <el-table-column prop="userId" :label="t('aiShopping.user')" width="80">
              <template #default="{ row }">{{ row.userId ?? '-' }}</template>
            </el-table-column>
            <el-table-column prop="queryText" :label="t('aiShopping.originalQuery')" min-width="140" show-overflow-tooltip />
            <el-table-column prop="correctedText" :label="t('aiShopping.correctedQuery')" min-width="140" show-overflow-tooltip />
            <el-table-column prop="resultCount" :label="t('aiShopping.resultCount')" width="80" align="center" />
            <el-table-column prop="responseTimeMs" :label="t('aiShopping.responseTime')" width="90" align="center" />
            <el-table-column prop="createdAt" :label="t('aiShopping.time')" width="180" />
          </el-table>
        </el-card>
      </el-tab-pane>
    </el-tabs>
  </div>
</template>

<style scoped>
.app-container {
  padding: 16px;
}
.page-header {
  display: flex;
  justify-content: space-between;
  align-items: center;
  margin-bottom: 16px;
}
.page-header-left {
  display: flex;
  align-items: baseline;
  gap: 12px;
}
.page-title {
  display: flex;
  align-items: center;
  gap: 8px;
  font-size: 20px;
  margin: 0;
}
.page-subtitle {
  color: #909399;
  font-size: 13px;
}
.mb-16 {
  margin-bottom: 16px;
}
.mt-16 {
  margin-top: 16px;
}
.provider-row {
  display: flex;
  align-items: center;
  gap: 12px;
  padding: 12px 0;
  border-bottom: 1px dashed #ebeef5;
}
.provider-row:last-child {
  border-bottom: none;
}
.provider-result {
  color: #67c23a;
  font-size: 13px;
}
.provider-result.error {
  color: #f56c6c;
}
</style>

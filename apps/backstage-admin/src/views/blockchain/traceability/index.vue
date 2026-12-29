<script setup lang="ts">
import { computed, ref, onMounted, type Component } from 'vue'
import { useI18n } from 'vue-i18n'
import { ElMessage } from 'element-plus'
import { Search, Plus, View, Check, Van, Box, Money } from '@element-plus/icons-vue'
import {
  registerProductAPI,
  getProductInfoAPI,
  getProductListAPI,
  getProductTraceIdsAPI,
  getTraceRecordAPI,
  getTraceEventsAPI,
  addTraceEventAPI,
  verifyProductAPI,
  type ProductInfo,
  type TraceRecord,
  type TraceEvent
} from '@/apis/traceability'
import { formatDateTime } from '@/utils/datetime'

const { t } = useI18n()

const listQuery = ref({ pageNum: 1, pageSize: 10, productId: '', status: '' })
const list = ref<ProductInfo[]>([])
const listLoading = ref(true)
const total = ref(0)

const productDialogVisible = ref(false)
const traceDialogVisible = ref(false)
const eventDialogVisible = ref(false)
const dialogLoading = ref(false)

const selectedProduct = ref<ProductInfo | null>(null)
const selectedTrace = ref<TraceRecord | null>(null)
const traceEvents = ref<TraceEvent[]>([])

const formData = ref({
  productId: '',
  productName: '',
  batchNumber: '',
  productionDate: '',
  expirationDate: '',
  manufacturer: ''
})

const eventFormData = ref({
  traceId: 0,
  eventType: 'PRODUCTION',
  location: '',
  description: '',
  operator: ''
})

const statusOptions = computed(() => [
  { label: t('traceabilityMessages.statusActive'), value: 'ACTIVE' },
  { label: t('traceabilityMessages.statusInactive'), value: 'INACTIVE' }
])

const traceTypeOptions = computed(() => [
  { label: t('traceabilityMessages.production'), value: 'PRODUCTION' },
  { label: t('traceabilityMessages.transportation'), value: 'TRANSPORTATION' },
  { label: t('traceabilityMessages.delivery'), value: 'DELIVERY' },
  { label: t('traceabilityMessages.sale'), value: 'SALE' }
])

const buildTraceabilityQuery = () => ({
  pageNum: listQuery.value.pageNum,
  pageSize: listQuery.value.pageSize,
  productId: listQuery.value.productId || undefined,
  status: listQuery.value.status || undefined
})

const reportTraceabilityLoadFailure = (error: unknown) => {
  console.error('Failed to load traceable products', error)
  list.value = []
  total.value = 0
  ElMessage.error(t('traceabilityMessages.loadProductsFailed'))
}

const getList = async () => {
  listLoading.value = true
  try {
    const response = await getProductListAPI(buildTraceabilityQuery())
    list.value = response.data.list ?? []
    total.value = response.data.total ?? list.value.length
  } catch (error: unknown) {
    reportTraceabilityLoadFailure(error)
  } finally {
    listLoading.value = false
  }
}

onMounted(() => {
  getList()
})

const handleSearch = () => getList()

const handleReset = () => {
  listQuery.value = { pageNum: 1, pageSize: 10, productId: '', status: '' }
  getList()
}

const validateTraceabilityForm = () => {
  const form = formData.value
  if (form.productId.trim() && form.productName.trim() && form.batchNumber.trim()) return true
  ElMessage.warning(t('traceabilityMessages.requiredFields'))
  return false
}

const buildTraceabilityPayload = () => ({
  ...formData.value,
  productId: formData.value.productId.trim(),
  productName: formData.value.productName.trim(),
  batchNumber: formData.value.batchNumber.trim(),
  manufacturer: formData.value.manufacturer.trim()
})

const resetTraceabilityForm = () => {
  formData.value = { productId: '', productName: '', batchNumber: '', productionDate: '', expirationDate: '', manufacturer: '' }
}

const reportTraceabilityRegisterFailure = (error: unknown) => {
  console.error('Failed to register traceable product', error)
  ElMessage.error(t('traceabilityMessages.registerFailed'))
}

const handleRegister = async () => {
  if (dialogLoading.value || !validateTraceabilityForm()) return
  dialogLoading.value = true
  try {
    await registerProductAPI(buildTraceabilityPayload())
    ElMessage.success(t('traceabilityMessages.registerSuccess'))
    productDialogVisible.value = false
    resetTraceabilityForm()
    await getList()
  } catch (error: unknown) {
    reportTraceabilityRegisterFailure(error)
  } finally {
    dialogLoading.value = false
  }
}

const handleViewTrace = async (row: ProductInfo) => {
  try {
    const productResponse = await getProductInfoAPI(row.productId)
    selectedProduct.value = productResponse.data
    const traceIdsResponse = await getProductTraceIdsAPI(row.productId)
    const traceIds = [...(traceIdsResponse.data ?? [])].sort((a, b) => b - a)
    const traceId = traceIds[0]
    selectedTrace.value = traceId ? (await getTraceRecordAPI(traceId)).data : null
    traceEvents.value = selectedTrace.value
      ? (await getTraceEventsAPI(selectedTrace.value.traceId)).data ?? []
      : []
    traceDialogVisible.value = true
  } catch (error: unknown) {
    console.error('Failed to load product trace information', error)
    ElMessage.error(t('traceabilityMessages.loadTraceFailed'))
  }
}

const resetEventForm = () => {
  eventFormData.value = { traceId: 0, eventType: 'PRODUCTION', location: '', description: '', operator: '' }
}

const buildEventPayload = () => ({
  eventType: eventFormData.value.eventType,
  location: eventFormData.value.location,
  description: eventFormData.value.description,
  operator: eventFormData.value.operator
})

const handleAddEvent = async () => {
  if (!eventFormData.value.location.trim() || !eventFormData.value.description.trim()) {
    ElMessage.warning(t('traceabilityMessages.eventRequiredFields'))
    return
  }
  dialogLoading.value = true
  try {
    await addTraceEventAPI(eventFormData.value.traceId, buildEventPayload())
    ElMessage.success(t('traceabilityMessages.eventAdded'))
    eventDialogVisible.value = false
    resetEventForm()
    if (selectedProduct.value) await handleViewTrace(selectedProduct.value)
  } catch (error: unknown) {
    console.error('Failed to add trace event', error)
    ElMessage.error(t('traceabilityMessages.addEventFailed'))
  } finally {
    dialogLoading.value = false
  }
}

const getLatestTraceId = async (productId: string) => {
  const response = await getProductTraceIdsAPI(productId)
  return [...(response.data ?? [])].sort((a, b) => b - a)[0] ?? null
}

const verifyTraceRecord = async (productId: string, traceId: number) => {
  const trace = await getTraceRecordAPI(traceId)
  return verifyProductAPI(productId, trace.data.batchNumber)
}

const reportTraceabilityVerificationFailure = (error: unknown) => {
  console.error('Failed to verify traceable product', error)
  ElMessage.error(t('traceabilityMessages.verificationRequestFailed'))
}

const handleVerify = async (row: ProductInfo) => {
  try {
    const traceId = await getLatestTraceId(row.productId)
    if (!traceId) return ElMessage.warning(t('traceabilityMessages.noTraceRecord'))
    const response = await verifyTraceRecord(row.productId, traceId)
    if (response.data?.verified) ElMessage.success(t('traceabilityMessages.verified'))
    else ElMessage.warning(t('traceabilityMessages.verificationFailed'))
  } catch (error: unknown) {
    reportTraceabilityVerificationFailure(error)
  }
}

type StatusTagType = 'info' | 'success'

const getStatusLabel = (isActive?: boolean) => isActive ? t('traceabilityMessages.statusActive') : t('traceabilityMessages.statusInactive')

const getStatusType = (isActive?: boolean): StatusTagType => isActive ? 'success' : 'info'

const getTraceTypeLabel = (type: string) => traceTypeOptions.value.find(item => item.value === type)?.label ?? type

const getEventIcon = (type: string): Component => {
  const iconMap: Record<string, Component> = {
    PRODUCTION: Box,
    TRANSPORTATION: Van,
    DELIVERY: View,
    SALE: Money
  }
  return iconMap[type] || Box
}
</script>

<template>
  <div class="traceability-container">
    <el-card class="search-card">
      <el-form :inline="true" :model="listQuery" class="search-form">
        <el-form-item :label="t('traceabilityMessages.productId')">
          <el-input v-model="listQuery.productId" :placeholder="t('traceabilityMessages.enterProductId')" clearable />
        </el-form-item>
        <el-form-item :label="t('traceabilityMessages.status')">
          <el-select v-model="listQuery.status" :placeholder="t('traceabilityMessages.selectStatus')" clearable>
            <el-option v-for="item in statusOptions" :key="item.value" :label="item.label" :value="item.value" />
          </el-select>
        </el-form-item>
        <el-form-item>
          <el-button type="primary" :icon="Search" @click="handleSearch">{{ t('common.search') }}</el-button>
          <el-button @click="handleReset">{{ t('common.reset') }}</el-button>
          <el-button type="success" :icon="Plus" @click="productDialogVisible = true">{{ t('traceabilityMessages.registerProduct') }}</el-button>
        </el-form-item>
      </el-form>
    </el-card>

    <el-card class="table-card">
      <el-table v-loading="listLoading" :data="list" border stripe>
        <el-table-column :label="t('traceabilityMessages.productId')" prop="productId" min-width="100" />
        <el-table-column :label="t('traceabilityMessages.productName')" prop="productName" min-width="150" />
        <el-table-column :label="t('traceabilityMessages.category')" prop="category" min-width="130" />
        <el-table-column :label="t('traceabilityMessages.status')" min-width="120">
          <template #default="{ row }">
            <el-tag :type="getStatusType(row.isActive)">
              {{ getStatusLabel(row.isActive) }}
            </el-tag>
          </template>
        </el-table-column>
        <el-table-column :label="t('traceabilityMessages.productionDate')" min-width="160">
          <template #default="{ row }">
            {{ row.productionDate ? formatDateTime(row.productionDate) : '-' }}
          </template>
        </el-table-column>
        <el-table-column :label="t('common.actions')" width="200" fixed="right">
          <template #default="{ row }">
            <el-button type="primary" size="small" :icon="View" @click="handleViewTrace(row)">{{ t('traceabilityMessages.trace') }}</el-button>
            <el-button type="success" size="small" :icon="Check" @click="handleVerify(row)">{{ t('traceabilityMessages.verify') }}</el-button>
          </template>
        </el-table-column>
      </el-table>
      <el-pagination
        v-model:current-page="listQuery.pageNum"
        v-model:page-size="listQuery.pageSize"
        :page-sizes="[10, 20, 50, 100]"
        :total="total"
        layout="total, sizes, prev, pager, next, jumper"
        @current-change="getList"
        @size-change="getList"
        class="pagination"
      />
    </el-card>

    <el-dialog v-model="productDialogVisible" :title="t('traceabilityMessages.registerProduct')" width="min(500px, calc(100vw - 32px))">
      <el-form :model="formData" label-width="140px">
        <el-form-item :label="t('traceabilityMessages.productId')" required>
          <el-input v-model="formData.productId" :placeholder="t('traceabilityMessages.enterProductId')" />
        </el-form-item>
        <el-form-item :label="t('traceabilityMessages.productName')" required>
          <el-input v-model="formData.productName" :placeholder="t('traceabilityMessages.enterProductName')" />
        </el-form-item>
        <el-form-item :label="t('traceabilityMessages.batchNumber')" required>
          <el-input v-model="formData.batchNumber" :placeholder="t('traceabilityMessages.enterBatchNumber')" />
        </el-form-item>
        <el-form-item :label="t('traceabilityMessages.productionDate')">
          <el-date-picker v-model="formData.productionDate" type="date" value-format="YYYY-MM-DD" :placeholder="t('traceabilityMessages.selectDate')" style="width: 100%" />
        </el-form-item>
        <el-form-item :label="t('traceabilityMessages.expirationDate')">
          <el-date-picker v-model="formData.expirationDate" type="date" value-format="YYYY-MM-DD" :placeholder="t('traceabilityMessages.selectDate')" style="width: 100%" />
        </el-form-item>
        <el-form-item :label="t('traceabilityMessages.manufacturer')">
          <el-input v-model="formData.manufacturer" :placeholder="t('traceabilityMessages.enterManufacturer')" />
        </el-form-item>
      </el-form>
      <template #footer>
        <el-button @click="productDialogVisible = false">{{ t('common.cancel') }}</el-button>
        <el-button type="primary" :loading="dialogLoading" @click="handleRegister">{{ t('traceabilityMessages.register') }}</el-button>
      </template>
    </el-dialog>

    <el-dialog v-model="traceDialogVisible" :title="t('traceabilityMessages.productTraceInformation')" width="min(700px, calc(100vw - 32px))">
      <div v-if="selectedProduct" class="product-info">
        <el-descriptions :column="2" border>
          <el-descriptions-item :label="t('traceabilityMessages.productId')">{{ selectedProduct.productId }}</el-descriptions-item>
          <el-descriptions-item :label="t('traceabilityMessages.productName')">{{ selectedProduct.productName }}</el-descriptions-item>
          <el-descriptions-item :label="t('traceabilityMessages.category')">{{ selectedProduct.category || '-' }}</el-descriptions-item>
          <el-descriptions-item :label="t('traceabilityMessages.status')">
            <el-tag :type="getStatusType(selectedProduct.isActive)">{{ getStatusLabel(selectedProduct.isActive) }}</el-tag>
          </el-descriptions-item>
          <el-descriptions-item :label="t('traceabilityMessages.manufacturer')">{{ selectedProduct.manufacturer || '-' }}</el-descriptions-item>
          <el-descriptions-item :label="t('traceabilityMessages.productionDate')">{{ selectedProduct.productionDate || '-' }}</el-descriptions-item>
        </el-descriptions>
      </div>

      <el-divider>{{ t('traceabilityMessages.traceEvents') }}</el-divider>

      <el-timeline>
        <el-timeline-item
          v-for="(event, index) in traceEvents"
          :key="`${event.traceId}-${event.timestamp}-${index}`"
          :timestamp="event.timestamp"
          :icon="getEventIcon(event.eventType)"
          :type="event.eventType === 'SALE' ? 'success' : event.eventType === 'PRODUCTION' ? 'primary' : 'warning'"
        >
          <el-card class="event-card">
            <h4>{{ getTraceTypeLabel(event.eventType) }}</h4>
            <p v-if="event.location">{{ t('traceabilityMessages.location') }}: {{ event.location }}</p>
            <p v-if="event.description">{{ t('traceabilityMessages.description') }}: {{ event.description }}</p>
            <p v-if="event.operator">{{ t('traceabilityMessages.operator') }}: {{ event.operator }}</p>
            <p v-if="event.extraData">{{ t('traceabilityMessages.extraData') }}: {{ event.extraData }}</p>
          </el-card>
        </el-timeline-item>
      </el-timeline>

      <div v-if="traceEvents.length === 0" class="no-events">
        <el-empty :description="t('traceabilityMessages.noTraceEvents')" />
      </div>

      <template #footer>
        <el-button @click="traceDialogVisible = false">{{ t('common.close') }}</el-button>
        <el-button type="primary" :disabled="!selectedTrace" @click="eventDialogVisible = true; eventFormData.traceId = selectedTrace?.traceId || 0">{{ t('traceabilityMessages.addEvent') }}</el-button>
      </template>
    </el-dialog>

    <el-dialog v-model="eventDialogVisible" :title="t('traceabilityMessages.addTraceEvent')" width="min(500px, calc(100vw - 32px))">
      <el-form :model="eventFormData" label-width="120px">
        <el-form-item :label="t('traceabilityMessages.eventType')">
          <el-select v-model="eventFormData.eventType" style="width: 100%">
            <el-option v-for="item in traceTypeOptions" :key="item.value" :label="item.label" :value="item.value" />
          </el-select>
        </el-form-item>
        <el-form-item :label="t('traceabilityMessages.location')">
          <el-input v-model="eventFormData.location" :placeholder="t('traceabilityMessages.enterLocation')" />
        </el-form-item>
        <el-form-item :label="t('traceabilityMessages.description')">
          <el-input v-model="eventFormData.description" type="textarea" :rows="3" :placeholder="t('traceabilityMessages.enterDescription')" />
        </el-form-item>
        <el-form-item :label="t('traceabilityMessages.operator')">
          <el-input v-model="eventFormData.operator" :placeholder="t('traceabilityMessages.enterOperator')" />
        </el-form-item>
      </el-form>
      <template #footer>
        <el-button @click="eventDialogVisible = false">{{ t('common.cancel') }}</el-button>
        <el-button type="primary" :loading="dialogLoading" @click="handleAddEvent">{{ t('common.add') }}</el-button>
      </template>
    </el-dialog>
  </div>
</template>

<style scoped>
.traceability-container {
  padding: 20px;
}

.search-card {
  margin-bottom: 20px;
}

.search-form {
  display: flex;
  flex-wrap: wrap;
  gap: 10px;
}

.table-card {
  min-height: 400px;
}

.pagination {
  margin-top: 20px;
  justify-content: flex-end;
}

.product-info {
  margin-bottom: 20px;
}

.event-card {
  margin-bottom: 10px;
}

.event-card h4 {
  margin: 0 0 10px 0;
}

.event-card p {
  margin: 5px 0;
  font-size: 14px;
  color: #666;
}

.tx-hash {
  font-family: monospace;
  font-size: 12px;
  color: #409eff;
}

.no-events {
  padding: 40px 0;
}
</style>
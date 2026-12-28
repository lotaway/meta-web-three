<template>
  <div class="app-container">
    <el-card class="filter-card">
      <el-form :inline="true" class="demo-form-inline">
        <el-form-item :label="t('tenantMessages.status')">
          <el-select v-model="listQuery.status"  :placeholder="t('tenantMessages.allStatuses')" clearable @change="handleSearch">
            <el-option v-for="item in statusOptions" :key="item.value" :label="item.label" :value="item.value" />
          </el-select>
        </el-form-item>
        <el-form-item>
          <el-button type="primary" @click="handleSearch">{{ t('common.search') }}</el-button>
          <el-button @click="handleReset">{{ t('common.reset') }}</el-button>
        </el-form-item>
      </el-form>
    </el-card>

    <el-card class="table-card">
      <el-table v-loading="listLoading" :data="list" stripe border>
        <el-table-column prop="id" :label="t('common.id')" width="80" />
        <el-table-column prop="name" :label="t('tenantMessages.name')" min-width="140" />
        <el-table-column prop="code" :label="t('tenantMessages.code')" width="120" />
        <el-table-column :label="t('tenantMessages.status')" width="110">
          <template #default="{ row }">
            <el-tag :type="statusType(row.status)" size="small">{{ statusLabel(row.status) }}</el-tag>
          </template>
        </el-table-column>
        <el-table-column prop="contactName" :label="t('tenantMessages.contact')" width="120" />
        <el-table-column prop="contactEmail" :label="t('tenantMessages.email')" min-width="180" />
        <el-table-column prop="contactPhone" :label="t('tenantMessages.phone')" width="130" />
        <el-table-column prop="createdAt" :label="t('tenantMessages.created')" width="170">
          <template #default="{ row }">{{ formatDate(row.createdAt) }}</template>
        </el-table-column>
        <el-table-column :label="t('common.actions')" width="260" fixed="right">
          <template #default="{ row }">
            <el-button type="primary" size="small" @click="handleView(row)">{{ t('tenantMessages.view') }}</el-button>
            <el-button v-if="row.status === 'PENDING'" type="success" size="small" @click="handleApprove(row)">{{ t('tenantMessages.approve') }}</el-button>
            <el-button v-if="row.status === 'PENDING'" type="warning" size="small" @click="handleReject(row)">{{ t('tenantMessages.reject') }}</el-button>
            <el-button v-if="row.status === 'APPROVED'" type="danger" size="small" @click="handleDisable(row)">{{ t('tenantMessages.disable') }}</el-button>
            <el-button type="info" size="small" @click="handleShop(row)">{{ t('tenantMessages.shop') }}</el-button>
          </template>
        </el-table-column>
      </el-table>
      <el-pagination
        v-show="total > 0"
        v-model:page-size="listQuery.pageSize"
        v-model:current-page="listQuery.pageNum"
        :page-sizes="[10, 20, 50]"
        :total="total"
        layout="total, sizes, prev, pager, next, jumper"
        @size-change="handleSizeChange"
        @current-change="handleCurrentChange"
      />
    </el-card>

    <el-dialog v-model="viewDialogVisible"  :title="t('tenantMessages.detailTitle')" width="min(600px, calc(100vw - 32px))">
      <el-descriptions v-if="currentTenant" :column="2" border>
        <el-descriptions-item  :label="t('common.id')" :span="1">{{ currentTenant.id }}</el-descriptions-item>
        <el-descriptions-item  :label="t('tenantMessages.status')" :span="1">
          <el-tag :type="statusType(currentTenant.status)" size="small">{{ statusLabel(currentTenant.status) }}</el-tag>
        </el-descriptions-item>
        <el-descriptions-item  :label="t('tenantMessages.name')" :span="2">{{ currentTenant.name }}</el-descriptions-item>
        <el-descriptions-item  :label="t('tenantMessages.code')" :span="2">{{ currentTenant.code }}</el-descriptions-item>
        <el-descriptions-item  :label="t('tenantMessages.contactName')" :span="2">{{ currentTenant.contactName }}</el-descriptions-item>
        <el-descriptions-item  :label="t('tenantMessages.email')" :span="2">{{ currentTenant.contactEmail }}</el-descriptions-item>
        <el-descriptions-item  :label="t('tenantMessages.phone')" :span="2">{{ currentTenant.contactPhone }}</el-descriptions-item>
        <el-descriptions-item  :label="t('tenantMessages.domain')" :span="2">{{ currentTenant.domain }}</el-descriptions-item>
        <el-descriptions-item  :label="t('tenantMessages.created')" :span="1">{{ formatDate(currentTenant.createdAt) }}</el-descriptions-item>
        <el-descriptions-item  :label="t('tenantMessages.updated')" :span="1">{{ formatDate(currentTenant.updatedAt) }}</el-descriptions-item>
      </el-descriptions>
    </el-dialog>

    <el-dialog v-model="shopDialogVisible"  :title="t('tenantMessages.shopManagement')" width="min(500px, calc(100vw - 32px))">
      <el-form v-if="currentShop" ref="shopFormRef" :model="currentShop" label-width="100px">
        <el-form-item  :label="t('tenantMessages.shopName')">
          <el-input v-model="currentShop.name" />
        </el-form-item>
        <el-form-item  :label="t('tenantMessages.description')">
          <el-input v-model="currentShop.description" type="textarea" :rows="3" />
        </el-form-item>
        <el-form-item  :label="t('tenantMessages.logoUrl')">
          <el-input v-model="currentShop.logo" />
        </el-form-item>
        <el-form-item  :label="t('tenantMessages.bannerUrl')">
          <el-input v-model="currentShop.banner" />
        </el-form-item>
        <el-form-item :label="t('tenantMessages.status')">
          <el-select v-model="currentShop.status">
            <el-option v-for="item in shopStatusOptions" :key="item.value" :label="item.label" :value="item.value" />
          </el-select>
        </el-form-item>
        <el-form-item  :label="t('tenantMessages.sortOrder')">
          <el-input-number v-model="currentShop.sortOrder" :min="0" />
        </el-form-item>
      </el-form>
      <p v-else>{{ t('tenantMessages.noShopConfigured') }}</p>
      <template #footer>
        <el-button @click="shopDialogVisible = false">{{ t('common.cancel') }}</el-button>
        <el-button v-if="currentShop" type="primary" @click="handleSaveShop">{{ t('common.save') }}</el-button>
      </template>
    </el-dialog>
  </div>
</template>

<script setup lang="ts">
import { ref, onMounted, onBeforeUnmount, computed } from 'vue'
import { ElMessage, ElMessageBox } from 'element-plus'
import { useI18n } from 'vue-i18n'
import type { TagType } from '@/types/ui'
import {
  getTenantListAPI, getTenantByIdAPI,
  approveTenantAPI, rejectTenantAPI, disableTenantAPI,
  getShopByTenantAPI, updateShopAPI,
  type Tenant, type TenantShop, type TenantQueryParam,
} from '@/apis/tenant'

const { t } = useI18n()

const listQuery = ref<TenantQueryParam>({ pageNum: 1, pageSize: 10 })
const list = ref<Tenant[]>([])
const listLoading = ref(true)
const total = ref(0)

let disposed = false
let listRequestId = 0
let detailRequestId = 0

onBeforeUnmount(() => {
  disposed = true
  listRequestId += 1
  detailRequestId += 1
})

const viewDialogVisible = ref(false)
const shopDialogVisible = ref(false)
const currentTenant = ref<Tenant | null>(null)
const currentShop = ref<TenantShop | null>(null)

const statusOptions = computed(() => [
  { label: t('tenantMessages.statusPending'), value: 'PENDING' },
  { label: t('tenantMessages.statusApproved'), value: 'APPROVED' },
  { label: t('tenantMessages.statusRejected'), value: 'REJECTED' },
  { label: t('tenantMessages.statusDisabled'), value: 'DISABLED' }
])

const shopStatusOptions = computed(() => [
  { label: t('tenantMessages.shopOpen'), value: 'OPEN' },
  { label: t('tenantMessages.shopClosed'), value: 'CLOSED' }
])

const statusType = (status?: string): TagType | undefined => {
  switch (status) {
    case 'APPROVED': return 'success'
    case 'PENDING': return 'warning'
    case 'REJECTED': return 'danger'
    case 'DISABLED': return 'info'
    default: return undefined
  }
}

const statusLabel = (status?: string) => {
  const labels: Record<string, string> = {
    PENDING: t('tenantMessages.statusPending'),
    APPROVED: t('tenantMessages.statusApproved'),
    REJECTED: t('tenantMessages.statusRejected'),
    DISABLED: t('tenantMessages.statusDisabled')
  }
  return labels[status || ''] || t('tenantMessages.statusUnknown')
}

function showOperationError(error: unknown) {
  if (error === 'cancel' || error === 'close') return
  console.error('Tenant management operation failed:', error)
  ElMessage.error(error instanceof Error ? error.message : t('message.operationFailed'))
}

const formatDate = (date?: string) => {
  if (!date) return ''
  return date.replace('T', ' ').substring(0, 19)
}

const fetchList = async () => {
  const requestId = ++listRequestId
  listLoading.value = true
  try {
    const res = await getTenantListAPI({ ...listQuery.value })
    if (disposed || requestId !== listRequestId) return
    list.value = res.data?.records ?? []
    total.value = res.data?.total ?? 0
  } catch (error: unknown) {
    if (disposed || requestId !== listRequestId) return
    showOperationError(error)
  } finally {
    if (!disposed && requestId === listRequestId) listLoading.value = false
  }
}

const handleSearch = () => {
  listQuery.value.pageNum = 1
  fetchList()
}

const handleReset = () => {
  listQuery.value = { pageNum: 1, pageSize: 10 }
  fetchList()
}

const handleView = async (row: Tenant) => {
  if (!Number.isSafeInteger(row.id) || row.id <= 0) return
  const requestId = ++detailRequestId
  try {
    const res = await getTenantByIdAPI(row.id)
    if (disposed || requestId !== detailRequestId) return
    currentTenant.value = res.data
    viewDialogVisible.value = true
  } catch (error: unknown) {
    if (!disposed && requestId === detailRequestId) showOperationError(error)
  }
}

const handleApprove = async (row: Tenant) => {
  try {
    await ElMessageBox.confirm(t('tenantMessages.approveConfirm', { name: row.name }), t('common.confirm'))
    await approveTenantAPI(row.id)
    ElMessage.success(t('message.operationSuccess'))
    await fetchList()
  } catch (error) {
    showOperationError(error)
  }
}

const handleReject = async (row: Tenant) => {
  try {
    await ElMessageBox.confirm(t('tenantMessages.rejectConfirm', { name: row.name }), t('common.confirm'))
    await rejectTenantAPI(row.id)
    ElMessage.success(t('message.operationSuccess'))
    await fetchList()
  } catch (error) {
    showOperationError(error)
  }
}

const handleDisable = async (row: Tenant) => {
  try {
    await ElMessageBox.confirm(t('tenantMessages.disableConfirm', { name: row.name }), t('common.confirm'))
    await disableTenantAPI(row.id)
    ElMessage.success(t('message.operationSuccess'))
    await fetchList()
  } catch (error) {
    showOperationError(error)
  }
}

const handleShop = async (row: Tenant) => {
  if (!Number.isSafeInteger(row.id) || row.id <= 0) return
  const requestId = ++detailRequestId
  try {
    const res = await getShopByTenantAPI(row.id)
    if (disposed || requestId !== detailRequestId) return
    currentShop.value = res.data ? { ...res.data, tenantId: res.data.tenantId ?? row.id } : { tenantId: row.id, name: '', status: 'CLOSED', sortOrder: 0 }
    shopDialogVisible.value = true
  } catch (error: unknown) {
    if (!disposed && requestId === detailRequestId) showOperationError(error)
  }
}

const handleSaveShop = async () => {
  const tenantId = currentShop.value?.tenantId
  if (!currentShop.value || !Number.isSafeInteger(tenantId) || !tenantId || tenantId <= 0) return
  try {
    await updateShopAPI(tenantId, currentShop.value)
    if (disposed) return
    ElMessage.success(t('message.operationSuccess'))
    shopDialogVisible.value = false
  } catch (error: unknown) {
    if (!disposed) showOperationError(error)
  }
}

const handleSizeChange = (val: number) => {
  listQuery.value.pageSize = val
  fetchList()
}

const handleCurrentChange = (val: number) => {
  listQuery.value.pageNum = val
  fetchList()
}

onMounted(() => fetchList())
</script>

<style scoped>
.filter-card { margin-bottom: 16px; }
.table-card { margin-bottom: 16px; }
</style>

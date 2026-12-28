<script setup lang="ts">
import { ref, onMounted, reactive, computed } from 'vue'
import { ElMessage, ElMessageBox } from 'element-plus'
import {
  listInventory,
  createInventory,
  confirmInventory,
  getInventoryStatistics,
  listAssets,
  type FixedAssetInventory,
  type AssetInventoryCreateParams,
  type InventoryStatistics,
  type FixedAsset
} from '@/apis/asset'
import { useI18n } from 'vue-i18n'

const { t } = useI18n()

const loading = ref(false)
const statsLoading = ref(false)
const dialogVisible = ref(false)
const currentPage = ref(1)
const pageSize = ref(10)

const statistics = ref<InventoryStatistics>({
  totalCount: 0,
  pendingCount: 0,
  completedCount: 0,
  discrepancyCount: 0,
  resultDistribution: []
})

const inventoryList = ref<FixedAssetInventory[]>([])
const assetList = ref<FixedAsset[]>([])
const total = computed(() => inventoryList.value.length)
const paginatedInventoryList = computed(() => {
  const start = (currentPage.value - 1) * pageSize.value
  return inventoryList.value.slice(start, start + pageSize.value)
})

const dialogTitle = computed(() => t('assetInventory.addTitle'))
const searchParams = reactive({ status: '' })

const initialFormData = (): Required<AssetInventoryCreateParams> => ({
  inventoryCode: '',
  inventoryName: '',
  inventoryDate: new Date().toISOString().split('T')[0] as string,
  departmentId: 0,
  departmentName: '',
  inventoryPerson: '',
  assetId: 0,
  assetCode: '',
  bookLocation: '',
  actualLocation: '',
  inventoryResult: '',
  discrepancyReason: '',
  handleMethod: '',
  remark: '',
  createdBy: 0,
  creatorName: ''
})

const formData = reactive(initialFormData())
const formRef = ref()

const statusOptions = computed(() => [
  { value: 'PENDING', label: t('assetInventory.statuses.pending') },
  { value: 'COMPLETED', label: t('assetInventory.statuses.completed') },
  { value: 'DISCREPANCY', label: t('assetInventory.statuses.discrepancy') }
])

const resultOptions = computed(() => [
  { value: 'MATCH', label: t('assetInventory.results.match') },
  { value: 'MISSING', label: t('assetInventory.results.missing') },
  { value: 'DAMAGED', label: t('assetInventory.results.damaged') },
  { value: 'EXTRA', label: t('assetInventory.results.extra') }
])

const formatDate = (date: string) => date ? date.split('T')[0] : '-'

const getStatusLabel = (status: string) =>
  statusOptions.value.find(option => option.value === status)?.label || status

const getStatusType = (status: string): 'primary' | 'success' | 'warning' | 'info' | 'danger' => {
  const types: Record<string, 'primary' | 'success' | 'warning' | 'info' | 'danger'> = {
    PENDING: 'warning',
    COMPLETED: 'success',
    DISCREPANCY: 'danger'
  }
  return types[status] || 'info'
}

const getResultLabel = (result: string) =>
  resultOptions.value.find(option => option.value === result)?.label || result

const loadStatistics = async () => {
  statsLoading.value = true
  try {
    const response = await getInventoryStatistics()
    statistics.value = response.data || statistics.value
  } catch (error) {
    console.error('Failed to load inventory statistics', error)
    ElMessage.error(t('assetInventory.loadStatisticsFailed'))
  } finally {
    statsLoading.value = false
  }
}

const loadAssets = async () => {
  try {
    const response = await listAssets()
    assetList.value = response.data || []
  } catch (error) {
    console.error('Failed to load assets', error)
    ElMessage.error(t('assetInventory.loadAssetsFailed'))
  }
}

const loadData = async () => {
  loading.value = true
  try {
    const params = searchParams.status ? { status: searchParams.status } : {}
    const response = await listInventory(params)
    inventoryList.value = response.data || []
    currentPage.value = Math.min(currentPage.value, Math.max(1, Math.ceil(total.value / pageSize.value)))
  } catch (error) {
    console.error('Failed to load inventory list', error)
    ElMessage.error(t('assetInventory.loadListFailed'))
  } finally {
    loading.value = false
  }
}

const handleSearch = () => {
  currentPage.value = 1
  void loadData()
}

const handleReset = () => {
  searchParams.status = ''
  currentPage.value = 1
  void loadData()
}

const handlePageChange = (page: number) => {
  currentPage.value = page
}

const handleSizeChange = (size: number) => {
  pageSize.value = size
  currentPage.value = 1
}

const handleAdd = () => {
  resetForm()
  dialogVisible.value = true
}

const handleAssetSelect = (assetId: number) => {
  const asset = assetList.value.find(item => item.id === assetId)
  if (!asset) return
  formData.assetCode = asset.assetCode || ''
  formData.bookLocation = asset.location || ''
}

const confirmInventoryResult = () => ElMessageBox.prompt(
  t('assetInventory.enterHandleResult'),
  t('assetInventory.confirmTitle'),
  {
    confirmButtonText: t('common.confirm'),
    cancelButtonText: t('common.cancel'),
    inputPattern: /.+/,
    inputErrorMessage: t('assetInventory.handleResultRequired')
  }
)

const handleConfirm = async (row: FixedAssetInventory) => {
  try {
    const { value: handleResult } = await confirmInventoryResult()
    await confirmInventory(row.id, { handleResult })
    ElMessage.success(t('assetInventory.confirmSuccess'))
    await Promise.all([loadData(), loadStatistics()])
  } catch (error) {
    if (error === 'cancel' || error === 'close') return
    console.error('Failed to confirm inventory', error)
    ElMessage.error(t('assetInventory.confirmFailed'))
  }
}

const submitForm = async () => {
  if (!formRef.value) return
  const valid = await formRef.value.validate().catch(() => false)
  if (!valid) return
  try {
    await createInventory({ ...formData })
    ElMessage.success(t('assetInventory.createSuccess'))
    dialogVisible.value = false
    await Promise.all([loadData(), loadStatistics()])
  } catch (error) {
    console.error('Failed to create inventory', error)
    ElMessage.error(t('assetInventory.createFailed'))
  }
}

const resetForm = () => {
  Object.assign(formData, initialFormData())
}

const cancelDialog = () => {
  dialogVisible.value = false
  resetForm()
}

onMounted(() => {
  void Promise.all([loadData(), loadStatistics(), loadAssets()])
})
</script>

<template>
  <div class="inventory-container">

    <el-row :gutter="20" class="stats-row">
      <el-col :xs="24" :sm="12" :md="6">
        <el-card shadow="hover" class="stat-card">
          <div class="stat-content">
            <div class="stat-label">{{ t('assetInventory.statistics.total') }}</div>
            <div class="stat-value">{{ statistics.totalCount }}</div>
          </div>
        </el-card>
      </el-col>
      <el-col :xs="24" :sm="12" :md="6">
        <el-card shadow="hover" class="stat-card">
          <div class="stat-content">
            <div class="stat-label">{{ t('assetInventory.statistics.pending') }}</div>
            <div class="stat-value" style="color: #E6A23C">{{ statistics.pendingCount }}</div>
          </div>
        </el-card>
      </el-col>
      <el-col :xs="24" :sm="12" :md="6">
        <el-card shadow="hover" class="stat-card">
          <div class="stat-content">
            <div class="stat-label">{{ t('assetInventory.statistics.completed') }}</div>
            <div class="stat-value" style="color: #67C23A">{{ statistics.completedCount }}</div>
          </div>
        </el-card>
      </el-col>
      <el-col :xs="24" :sm="12" :md="6">
        <el-card shadow="hover" class="stat-card">
          <div class="stat-content">
            <div class="stat-label">{{ t('assetInventory.statistics.discrepancy') }}</div>
            <div class="stat-value" style="color: #F56C6C">{{ statistics.discrepancyCount }}</div>
          </div>
        </el-card>
      </el-col>
    </el-row>

    <el-card class="search-card">
      <el-form :model="searchParams" inline>
        <el-form-item :label="t('assetInventory.status')">
          <el-select v-model="searchParams.status" :placeholder="t('assetInventory.selectStatus')" clearable>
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
      <div class="table-header">
        <el-button type="primary" @click="handleAdd">{{ t('assetInventory.addTitle') }}</el-button>
      </div>

      <el-table :data="paginatedInventoryList" v-loading="loading" stripe>
        <el-table-column prop="inventoryCode" :label="t('assetInventory.inventoryCode')" width="140" />
        <el-table-column prop="inventoryName" :label="t('assetInventory.inventoryName')" min-width="150" />
        <el-table-column prop="inventoryDate" :label="t('assetInventory.date')" width="100">
          <template #default="{ row }">
            {{ formatDate(row.inventoryDate) }}
          </template>
        </el-table-column>
        <el-table-column prop="departmentName" :label="t('assetInventory.department')" width="120" />
        <el-table-column prop="inventoryPerson" :label="t('assetInventory.person')" width="100" />
        <el-table-column prop="assetCode" :label="t('assetInventory.assetCode')" width="120" />
        <el-table-column prop="bookLocation" :label="t('assetInventory.bookLocation')" width="120" />
        <el-table-column prop="actualLocation" :label="t('assetInventory.actualLocation')" width="120" />
        <el-table-column prop="inventoryResult" :label="t('assetInventory.result')" width="100">
          <template #default="{ row }">
            <el-tag v-if="row.inventoryResult" :type="row.inventoryResult === 'MATCH' ? 'success' : 'danger'">
              {{ getResultLabel(row.inventoryResult) }}
            </el-tag>
            <span v-else>-</span>
          </template>
        </el-table-column>
        <el-table-column prop="status" :label="t('assetInventory.status')" width="100">
          <template #default="{ row }">
            <el-tag :type="getStatusType(row.status)">{{ getStatusLabel(row.status) }}</el-tag>
          </template>
        </el-table-column>
        <el-table-column :label="t('assetInventory.actions')" width="120" fixed="right">
          <template #default="{ row }">
            <el-button type="success" link @click="handleConfirm(row as FixedAssetInventory)" :disabled="row.status === 'COMPLETED'">
              {{ t('assetInventory.confirm') }}
            </el-button>
          </template>
        </el-table-column>
      </el-table>

      <el-pagination
        v-model:current-page="currentPage"
        v-model:page-size="pageSize"
        :total="total"
        :page-sizes="[10, 20, 50, 100]"
        layout="total, sizes, prev, pager, next, jumper"
        @current-change="handlePageChange"
        @size-change="handleSizeChange"
        class="pagination"
      />
    </el-card>

    <el-dialog v-model="dialogVisible" :title="dialogTitle" width="min(700px, calc(100vw - 32px))" destroy-on-close>
      <el-form ref="formRef" :model="formData" label-width="140px">
        <el-row :gutter="20">
          <el-col :xs="24" :md="12">
            <el-form-item :label="t('assetInventory.inventoryCode')">
              <el-input v-model="formData.inventoryCode" :placeholder="t('assetInventory.enterCode')" />
            </el-form-item>
          </el-col>
          <el-col :xs="24" :md="12">
            <el-form-item :label="t('assetInventory.inventoryName')">
              <el-input v-model="formData.inventoryName" :placeholder="t('assetInventory.enterName')" />
            </el-form-item>
          </el-col>
        </el-row>
        <el-row :gutter="20">
          <el-col :xs="24" :md="12">
            <el-form-item :label="t('assetInventory.inventoryDate')">
              <el-date-picker v-model="formData.inventoryDate" type="date" :placeholder="t('assetInventory.selectDate')" value-format="YYYY-MM-DD" style="width: 100%" />
            </el-form-item>
          </el-col>
          <el-col :xs="24" :md="12">
            <el-form-item :label="t('assetInventory.department')">
              <el-input v-model="formData.departmentName" :placeholder="t('assetInventory.enterDepartment')" />
            </el-form-item>
          </el-col>
        </el-row>
        <el-row :gutter="20">
          <el-col :xs="24" :md="12">
            <el-form-item :label="t('assetInventory.person')">
              <el-input v-model="formData.inventoryPerson" :placeholder="t('assetInventory.enterPerson')" />
            </el-form-item>
          </el-col>
          <el-col :xs="24" :md="12">
            <el-form-item :label="t('assetInventory.asset')">
              <el-select v-model="formData.assetId" :placeholder="t('assetInventory.selectAsset')" style="width: 100%" @change="handleAssetSelect">
                <el-option v-for="asset in assetList" :key="asset.id" :label="`${asset.assetCode} - ${asset.assetName}`" :value="asset.id" />
              </el-select>
            </el-form-item>
          </el-col>
        </el-row>
        <el-row :gutter="20">
          <el-col :xs="24" :md="12">
            <el-form-item :label="t('assetInventory.bookLocation')">
              <el-input v-model="formData.bookLocation" :placeholder="t('assetInventory.enterBookLocation')" />
            </el-form-item>
          </el-col>
          <el-col :xs="24" :md="12">
            <el-form-item :label="t('assetInventory.actualLocation')">
              <el-input v-model="formData.actualLocation" :placeholder="t('assetInventory.enterActualLocation')" />
            </el-form-item>
          </el-col>
        </el-row>
        <el-row :gutter="20">
          <el-col :span="24">
            <el-form-item :label="t('assetInventory.remark')">
              <el-input v-model="formData.remark" type="textarea" :rows="2" :placeholder="t('assetInventory.enterRemark')" />
            </el-form-item>
          </el-col>
        </el-row>
      </el-form>
      <template #footer>
        <el-button @click="cancelDialog">{{ t('common.cancel') }}</el-button>
        <el-button type="primary" @click="submitForm">{{ t('common.confirm') }}</el-button>
      </template>
    </el-dialog>
  </div>
</template>

<style scoped>
.inventory-container {
  padding: 20px;
}

.stats-row {
  margin-bottom: 20px;
}

.stat-card {
  text-align: center;
}

.stat-content {
  padding: 10px;
}

.stat-label {
  font-size: 14px;
  color: #909399;
  margin-bottom: 8px;
}

.stat-value {
  font-size: 24px;
  font-weight: bold;
  color: #303133;
}

.search-card {
  margin-bottom: 20px;
}

.table-card {
  margin-bottom: 20px;
}

.table-header {
  margin-bottom: 15px;
}

.pagination {
  margin-top: 20px;
  justify-content: flex-end;
}
</style>

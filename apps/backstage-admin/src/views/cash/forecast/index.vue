<script setup lang="ts">
import { ref, onMounted, reactive } from 'vue'
import { ElMessage, ElMessageBox } from 'element-plus'
import { createCashFlowForecastAPI, listCashFlowForecastsAPI, deleteCashFlowForecastAPI } from '@/apis/cash'
import type { CashFlowForecast } from '@/apis/cash'
import { DEFAULT_PAGE_SIZE } from '@/constants'
import { getLocale, t } from '@/locales'
import { Search, Plus, Delete } from '@element-plus/icons-vue'

const listQuery = reactive({
  pageNum: 1,
  pageSize: DEFAULT_PAGE_SIZE,
  forecastDate: ''
})
const list = ref<CashFlowForecast[]>([])
const total = ref(0)
const listLoading = ref(true)
const dialogVisible = ref(false)
const saveLoading = ref(false)
const forecastForm = reactive({
  forecastDate: '',
  startDate: '',
  endDate: '',
  currency: 'CNY',
  openingBalance: 0,
  remark: '',
  items: [] as Array<{
    categoryCode: string
    categoryName: string
    flowDirection: string
    amount: number
    predictedDate: string
    description: string
    confidenceLevel: number
    remark: string
  }>
})

const getList = async () => {
  listLoading.value = true
  try {
    const params: Record<string, any> = {}
    if (listQuery.forecastDate) params.forecastDate = listQuery.forecastDate
    
    const response = await listCashFlowForecastsAPI(params)
    list.value = response.data || []
    total.value = response.data?.length || 0
  } catch (error) {
    console.error('Failed to load forecast list:', error)
    ElMessage.error(t('cash.forecast.loadFailed'))
  } finally {
    listLoading.value = false
  }
}

const handleSearch = () => {
  listQuery.pageNum = 1
  getList()
}

const handleReset = () => {
  listQuery.forecastDate = ''
  listQuery.pageNum = 1
  getList()
}

const handleAdd = () => {
  Object.assign(forecastForm, {
    forecastDate: '',
    startDate: '',
    endDate: '',
    currency: 'CNY',
    openingBalance: 0,
    remark: '',
    items: []
  })
  dialogVisible.value = true
}

const handleAddItem = () => {
  forecastForm.items.push({
    categoryCode: '',
    categoryName: '',
    flowDirection: 'INFLOW',
    amount: 0,
    predictedDate: '',
    description: '',
    confidenceLevel: 100,
    remark: ''
  })
}

const handleCreate = async () => {
  if (!forecastForm.forecastDate || !forecastForm.startDate || !forecastForm.endDate
      || forecastForm.startDate > forecastForm.endDate || forecastForm.openingBalance < 0) {
    ElMessage.warning(t('cash.forecast.requiredFields'))
    return
  }
  const invalidItem = forecastForm.items.some(item =>
    !item.categoryCode.trim() || !item.categoryName.trim() || !item.predictedDate
    || item.amount < 0 || item.predictedDate < forecastForm.startDate
    || item.predictedDate > forecastForm.endDate
  )
  if (invalidItem) {
    ElMessage.warning(t('cash.forecast.invalidItem'))
    return
  }
  saveLoading.value = true
  try {
    await createCashFlowForecastAPI({
      forecastDate: forecastForm.forecastDate,
      startDate: forecastForm.startDate,
      endDate: forecastForm.endDate,
      currency: forecastForm.currency || 'CNY',
      openingBalance: forecastForm.openingBalance,
      remark: forecastForm.remark,
      items: forecastForm.items
    })
    ElMessage.success(t('cash.forecast.createSuccess'))
    dialogVisible.value = false
    await getList()
  } catch (error) {
    console.error('Failed to create forecast:', error)
    ElMessage.error(t('cash.forecast.createFailed'))
  } finally {
    saveLoading.value = false
  }
}

const handleDelete = async (row: CashFlowForecast) => {
  try {
    await ElMessageBox.confirm(t('cash.forecast.confirmDelete'), t('common.warning'), {
      confirmButtonText: t('common.confirm'),
      cancelButtonText: t('common.cancel'),
      type: 'warning'
    })
    await deleteCashFlowForecastAPI(row.id)
    ElMessage.success(t('cash.forecast.deleteSuccess'))
    getList()
  } catch (error) {
    if (error !== 'cancel' && error !== 'close') {
      console.error('Failed to delete forecast:', error)
      ElMessage.error(t('cash.forecast.deleteFailed'))
    }
  }
}

const formatMoney = (value: number | undefined | null) => {
  if (value === undefined || value === null) return '0.00'
  return new Intl.NumberFormat(getLocale(), { minimumFractionDigits: 2, maximumFractionDigits: 2 }).format(value)
}

onMounted(() => {
  getList()
})
</script>

<template>
  <div class="forecast-container">
    <el-card>
      <template #header>
        <div class="card-header">
          <span>{{ t('cash.forecast.title') }}</span>
          <el-button type="primary" @click="handleAdd">
            <el-icon><Plus /></el-icon>
            {{ t('common.add') }}
          </el-button>
        </div>
      </template>
      
      <el-table v-loading="listLoading" :data="list" border style="width: 100%">
        <el-table-column prop="id"  :label="t('cash.forecast.id')" width="80" />
        <el-table-column prop="forecastNo"  :label="t('cash.forecast.forecastNo')" width="180" />
        <el-table-column prop="forecastDate"  :label="t('cash.forecast.forecastDate')" width="150" />
        <el-table-column prop="startDate"  :label="t('cash.forecast.startDate')" width="120" />
        <el-table-column prop="endDate"  :label="t('cash.forecast.endDate')" width="120" />
        <el-table-column prop="openingBalance"  :label="t('cash.forecast.openingBalance')" width="150">
          <template #default="{ row }">
            ¥{{ formatMoney(row.openingBalance) }}
          </template>
        </el-table-column>
        <el-table-column prop="predictedInflow"  :label="t('cash.forecast.predictedInflow')" width="150">
          <template #default="{ row }">
            ¥{{ formatMoney(row.predictedInflow) }}
          </template>
        </el-table-column>
        <el-table-column prop="predictedOutflow"  :label="t('cash.forecast.predictedOutflow')" width="150">
          <template #default="{ row }">
            ¥{{ formatMoney(row.predictedOutflow) }}
          </template>
        </el-table-column>
        <el-table-column prop="predictedClosingBalance"  :label="t('cash.forecast.predictedClosing')" width="150">
          <template #default="{ row }">
            ¥{{ formatMoney(row.predictedClosingBalance) }}
          </template>
        </el-table-column>
        <el-table-column prop="createdAt"  :label="t('cash.forecast.createdAt')" width="180" />
        <el-table-column fixed="right"  :label="t('cash.forecast.operations')" width="100">
          <template #default="{ row }">
            <el-button link type="danger" size="small" @click="handleDelete(row as CashFlowForecast)">{{ t('common.delete') }}</el-button>
          </template>
        </el-table-column>
      </el-table>
    </el-card>
    <el-dialog v-model="dialogVisible" :title="t('cash.forecast.createTitle')" width="900px">
      <el-form :model="forecastForm" label-width="140px">
        <el-row :gutter="16">
          <el-col :span="12">
            <el-form-item :label="t('cash.forecast.forecastDate')">
              <el-date-picker v-model="forecastForm.forecastDate" type="date" value-format="YYYY-MM-DD" />
            </el-form-item>
          </el-col>
          <el-col :span="12">
            <el-form-item :label="t('cash.forecast.currency')">
              <el-input v-model="forecastForm.currency" />
            </el-form-item>
          </el-col>
          <el-col :span="12">
            <el-form-item :label="t('cash.forecast.startDate')">
              <el-date-picker v-model="forecastForm.startDate" type="date" value-format="YYYY-MM-DD" />
            </el-form-item>
          </el-col>
          <el-col :span="12">
            <el-form-item :label="t('cash.forecast.endDate')">
              <el-date-picker v-model="forecastForm.endDate" type="date" value-format="YYYY-MM-DD" />
            </el-form-item>
          </el-col>
          <el-col :span="12">
            <el-form-item :label="t('cash.forecast.openingBalance')">
              <el-input-number v-model="forecastForm.openingBalance" :min="0" :precision="2" />
            </el-form-item>
          </el-col>
          <el-col :span="24">
            <el-form-item :label="t('cash.forecast.remark')">
              <el-input v-model="forecastForm.remark" type="textarea" />
            </el-form-item>
          </el-col>
        </el-row>
        <el-divider>{{ t('cash.forecast.items') }}</el-divider>
        <el-button type="primary" plain @click="handleAddItem">{{ t('cash.forecast.addItem') }}</el-button>
        <el-table :data="forecastForm.items" border>
          <el-table-column :label="t('cash.forecast.categoryCode')" min-width="130">
            <template #default="{ row }">
              <el-input v-model="row.categoryCode" />
            </template>
          </el-table-column>
          <el-table-column :label="t('cash.forecast.categoryName')" min-width="130">
            <template #default="{ row }">
              <el-input v-model="row.categoryName" />
            </template>
          </el-table-column>
          <el-table-column :label="t('cash.forecast.flowDirection')" width="130">
            <template #default="{ row }">
              <el-select v-model="row.flowDirection">
                <el-option :label="t('cash.forecast.inflow')" value="INFLOW" />
                <el-option :label="t('cash.forecast.outflow')" value="OUTFLOW" />
              </el-select>
            </template>
          </el-table-column>
          <el-table-column :label="t('cash.forecast.amount')" width="140">
            <template #default="{ row }">
              <el-input-number v-model="row.amount" :min="0" :precision="2" />
            </template>
          </el-table-column>
          <el-table-column :label="t('cash.forecast.predictedDate')" width="150">
            <template #default="{ row }">
              <el-date-picker v-model="row.predictedDate" type="date" value-format="YYYY-MM-DD" />
            </template>
          </el-table-column>
          <el-table-column :label="t('cash.forecast.confidenceLevel')" width="130">
            <template #default="{ row }">
              <el-input-number v-model="row.confidenceLevel" :min="0" :max="100" />
            </template>
          </el-table-column>
          <el-table-column :label="t('common.actions')" width="90">
            <template #default="{ $index }">
              <el-button link type="danger" @click="forecastForm.items.splice($index, 1)">{{ t('common.delete') }}</el-button>
            </template>
          </el-table-column>
        </el-table>
      </el-form>
      <template #footer>
        <el-button @click="dialogVisible = false">{{ t('common.cancel') }}</el-button>
        <el-button type="primary" :loading="saveLoading" @click="handleCreate">{{ t('common.save') }}</el-button>
      </template>
    </el-dialog>
  </div>
</template>

<style scoped>
.forecast-container {
  padding: 20px;
}

.card-header {
  display: flex;
  justify-content: space-between;
  align-items: center;
}
</style>
<script setup lang="ts">
import { computed, ref, onMounted } from 'vue'
import { useI18n } from 'vue-i18n'
import { ElMessage } from 'element-plus'
import { Search, Plus, Location, Van } from '@element-plus/icons-vue'
import {
  getRoutePlansAPI,
  getVehiclesAPI,
  getAvailableVehiclesAPI,
  createRoutePlanAPI,
  optimizeRouteAPI,
  startRouteAPI,
  completeRouteAPI,
  type RoutePlan,
  type Vehicle
} from '@/apis/routeOptimizer'
import { formatDateTime } from '@/utils/datetime'

const { t } = useI18n()

const listQuery = ref({ pageNum: 1, pageSize: 10, status: '' })
const list = ref<RoutePlan[]>([])
const listLoading = ref(true)
const total = ref(0)

const vehicleList = ref<Vehicle[]>([])
const availableVehicles = ref<Vehicle[]>([])

const dialogVisible = ref(false)
const dialogLoading = ref(false)
const formData = ref({
  planName: '',
  vehicleCode: '',
  optimizationType: 'BALANCED'
})

const statusOptions = computed(() => [
  { label: t('ai.routeOptimizer.statuses.draft'), value: 'DRAFT' },
  { label: t('ai.routeOptimizer.statuses.pending'), value: 'PENDING' },
  { label: t('ai.routeOptimizer.statuses.optimizing'), value: 'OPTIMIZING' },
  { label: t('ai.routeOptimizer.statuses.inProgress'), value: 'IN_PROGRESS' },
  { label: t('ai.routeOptimizer.statuses.completed'), value: 'COMPLETED' },
  { label: t('ai.routeOptimizer.statuses.cancelled'), value: 'CANCELLED' }
])

const optimizationTypeOptions = computed(() => [
  { label: t('ai.routeOptimizer.optimizationTypes.distance'), value: 'DISTANCE' },
  { label: t('ai.routeOptimizer.optimizationTypes.time'), value: 'TIME' },
  { label: t('ai.routeOptimizer.optimizationTypes.cost'), value: 'COST' },
  { label: t('ai.routeOptimizer.optimizationTypes.balanced'), value: 'BALANCED' }
])

const getList = async () => {
  listLoading.value = true
  try {
    const response = await getRoutePlansAPI(listQuery.value)
    list.value = response.data || []
    total.value = response.data?.length || 0
  } catch (error) {
    ElMessage.error(t('ai.routeOptimizer.loadRoutePlansFailed'))
  } finally {
    listLoading.value = false
  }
}

const loadVehicles = async () => {
  try {
    const [allVehicles, available] = await Promise.all([
      getVehiclesAPI(),
      getAvailableVehiclesAPI()
    ])
    vehicleList.value = allVehicles.data || []
    availableVehicles.value = available.data || []
  } catch (error) {
    console.error('Failed to load vehicles', error)
    ElMessage.error(t('ai.routeOptimizer.loadVehiclesFailed'))
  }
}

onMounted(() => {
  getList()
  loadVehicles()
})

const handleSearch = () => getList()

const handleReset = () => {
  listQuery.value = { pageNum: 1, pageSize: 10, status: '' }
  getList()
}

const handleCreate = async () => {
  if (!formData.value.planName || !formData.value.vehicleCode) {
    ElMessage.warning(t('ai.routeOptimizer.requiredFields'))
    return
  }
  dialogLoading.value = true
  try {
    await createRoutePlanAPI(formData.value)
    ElMessage.success(t('ai.routeOptimizer.createSuccess'))
    dialogVisible.value = false
    formData.value = { planName: '', vehicleCode: '', optimizationType: 'BALANCED' }
    getList()
  } catch (error) {
    ElMessage.error(t('ai.routeOptimizer.createFailed'))
  } finally {
    dialogLoading.value = false
  }
}

const handleOptimize = async (row: RoutePlan) => {
  try {
    await optimizeRouteAPI(row.id)
    ElMessage.success(t('ai.routeOptimizer.optimizeSuccess'))
    await getList()
  } catch (error) {
    ElMessage.error(t('ai.routeOptimizer.optimizeFailed'))
  }
}

const handleStart = async (row: RoutePlan) => {
  try {
    await startRouteAPI(row.id)
    ElMessage.success(t('ai.routeOptimizer.startSuccess'))
    await getList()
  } catch (error) {
    ElMessage.error(t('ai.routeOptimizer.startFailed'))
  }
}

const handleComplete = async (row: RoutePlan) => {
  try {
    await completeRouteAPI(row.id)
    ElMessage.success(t('ai.routeOptimizer.completeSuccess'))
    await getList()
  } catch (error) {
    ElMessage.error(t('ai.routeOptimizer.completeFailed'))
  }
}

const getStatusLabel = (status: string) => {
  const option = statusOptions.value.find(s => s.value === status)
  return option?.label || status
}

const getOptimizationTypeLabel = (type: string) => {
  const option = optimizationTypeOptions.value.find(o => o.value === type)
  return option?.label || type
}

type StatusTagType = 'info' | 'warning' | 'primary' | 'success' | 'danger'

const getStatusType = (status: string): StatusTagType => {
  const statusMap: Record<string, StatusTagType> = {
    DRAFT: 'info',
    PENDING: 'warning',
    OPTIMIZING: 'primary',
    IN_PROGRESS: 'primary',
    COMPLETED: 'success',
    CANCELLED: 'danger'
  }
  return statusMap[status] || 'info'
}
</script>

<template>
  <div class="route-optimizer-container">
    <el-card class="search-card">
      <el-form :inline="true" :model="listQuery" class="search-form">
        <el-form-item :label="t('ai.routeOptimizer.status')">
          <el-select v-model="listQuery.status" :placeholder="t('ai.routeOptimizer.selectStatus')" clearable>
            <el-option v-for="item in statusOptions" :key="item.value" :label="item.label" :value="item.value" />
          </el-select>
        </el-form-item>
        <el-form-item>
          <el-button type="primary" :icon="Search" @click="handleSearch">{{ t('ai.routeOptimizer.search') }}</el-button>
          <el-button @click="handleReset">{{ t('ai.routeOptimizer.reset') }}</el-button>
          <el-button type="success" :icon="Plus" @click="dialogVisible = true">{{ t('ai.routeOptimizer.createRoute') }}</el-button>
        </el-form-item>
      </el-form>
    </el-card>

    <el-card class="table-card">
      <el-table v-loading="listLoading" :data="list" border stripe>
        <el-table-column :label="t('ai.routeOptimizer.id')" prop="id" width="80" />
        <el-table-column :label="t('ai.routeOptimizer.planName')" prop="planName" min-width="150" />
        <el-table-column :label="t('ai.routeOptimizer.vehicle')" prop="vehicleCode" min-width="100" />
        <el-table-column :label="t('ai.routeOptimizer.optimization')" min-width="100">
          <template #default="{ row }">
            {{ getOptimizationTypeLabel(row.optimizationType) }}
          </template>
        </el-table-column>
        <el-table-column :label="t('ai.routeOptimizer.status')" min-width="120">
          <template #default="{ row }">
            <el-tag :type="getStatusType(row.status)">
              {{ getStatusLabel(row.status) }}
            </el-tag>
          </template>
        </el-table-column>
        <el-table-column :label="t('ai.routeOptimizer.totalDistance')" prop="totalDistance" min-width="120">
          <template #default="{ row }">
            {{ row.totalDistance ? `${row.totalDistance.toFixed(2)} km` : '-' }}
          </template>
        </el-table-column>
        <el-table-column :label="t('ai.routeOptimizer.totalCost')" prop="totalCost" min-width="100">
          <template #default="{ row }">
            {{ row.totalCost ? `$${row.totalCost.toFixed(2)}` : '-' }}
          </template>
        </el-table-column>
        <el-table-column :label="t('ai.routeOptimizer.createdAt')" min-width="160">
          <template #default="{ row }">
            {{ row.createdAt ? formatDateTime(row.createdAt) : '-' }}
          </template>
        </el-table-column>
        <el-table-column :label="t('ai.routeOptimizer.actions')" width="280" fixed="right">
          <template #default="{ row }">
            <el-button
              v-if="row.status === 'PENDING'"
              type="primary"
              size="small"
              :icon="Location"
              @click="handleOptimize(row as RoutePlan)"
            >
              {{ t('ai.routeOptimizer.optimize') }}
            </el-button>
            <el-button
              v-if="row.status === 'OPTIMIZING' || row.status === 'PENDING'"
              type="success"
              size="small"
              @click="handleStart(row as RoutePlan)"
            >
              {{ t('ai.routeOptimizer.start') }}
            </el-button>
            <el-button
              v-if="row.status === 'IN_PROGRESS'"
              type="warning"
              size="small"
              @click="handleComplete(row as RoutePlan)"
            >
              {{ t('ai.routeOptimizer.complete') }}
            </el-button>
          </template>
        </el-table-column>
      </el-table>
    </el-card>

    <el-dialog v-model="dialogVisible" :title="t('ai.routeOptimizer.createRoutePlan')" width="min(500px, calc(100vw - 32px))">
      <el-form :model="formData" label-width="120px">
        <el-form-item :label="t('ai.routeOptimizer.planName')" required>
          <el-input v-model="formData.planName" :placeholder="t('ai.routeOptimizer.enterPlanName')" />
        </el-form-item>
        <el-form-item :label="t('ai.routeOptimizer.vehicle')" required>
          <el-select v-model="formData.vehicleCode" :placeholder="t('ai.routeOptimizer.selectVehicle')" style="width: 100%">
            <el-option
              v-for="vehicle in availableVehicles"
              :key="vehicle.vehicleCode"
              :label="`${vehicle.vehicleCode} - ${vehicle.vehicleNumber}`"
              :value="vehicle.vehicleCode"
            />
          </el-select>
        </el-form-item>
        <el-form-item :label="t('ai.routeOptimizer.optimizationType')">
          <el-select v-model="formData.optimizationType" style="width: 100%">
            <el-option
              v-for="item in optimizationTypeOptions"
              :key="item.value"
              :label="item.label"
              :value="item.value"
            />
          </el-select>
        </el-form-item>
      </el-form>
      <template #footer>
        <el-button @click="dialogVisible = false">{{ t('ai.routeOptimizer.cancel') }}</el-button>
        <el-button type="primary" :loading="dialogLoading" @click="handleCreate">{{ t('ai.routeOptimizer.create') }}</el-button>
      </template>
    </el-dialog>
  </div>
</template>

<style scoped>
.route-optimizer-container {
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
</style>
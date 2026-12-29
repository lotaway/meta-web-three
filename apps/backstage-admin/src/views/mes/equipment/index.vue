<template>
  <div class="equipment-container">
    <el-card class="filter-card">
      <el-form :inline="true" :model="queryParams" class="filter-form">
        <el-form-item :label="t('mes.equipment.equipmentCode')">
          <el-input v-model="queryParams.equipmentCode" :placeholder="t('mes.equipment.equipmentCodePlaceholder')" clearable />
        </el-form-item>
        <el-form-item :label="t('mes.equipment.equipmentName')">
          <el-input v-model="queryParams.equipmentName" :placeholder="t('mes.equipment.equipmentNamePlaceholder')" clearable />
        </el-form-item>
        <el-form-item :label="t('mes.equipment.status')">
          <el-select v-model="queryParams.status" :placeholder="t('mes.equipment.statusPlaceholder')" clearable>
            <el-option :label="t('mes.equipment.statusIdle')" value="IDLE" />
            <el-option :label="t('mes.equipment.statusRunning')" value="RUNNING" />
            <el-option :label="t('mes.equipment.statusBreakdown')" value="BREAKDOWN" />
            <el-option :label="t('mes.equipment.statusMaintenance')" value="MAINTENANCE" />
            <el-option :label="t('mes.equipment.statusOffline')" value="OFFLINE" />
            <el-option :label="t('mes.equipment.statusOnline')" value="ONLINE" />
          </el-select>
        </el-form-item>
        <el-form-item>
          <el-button type="primary" @click="handleQuery">{{ t('common.query') }}</el-button>
          <el-button @click="resetQuery">{{ t('common.reset') }}</el-button>
        </el-form-item>
      </el-form>
    </el-card>

    <el-card>
      <div class="toolbar">
        <el-button type="primary" @click="handleAdd">{{ t('mes.equipment.add') }}</el-button>
      </div>

      <el-table :data="equipmentList" v-loading="loading" border stripe>
        <el-table-column :label="t('common.id')" prop="id" width="80" />
        <el-table-column :label="t('mes.equipment.equipmentCode')" prop="equipmentCode" width="150" />
        <el-table-column :label="t('mes.equipment.equipmentName')" prop="equipmentName" width="180" />
        <el-table-column :label="t('mes.equipment.equipmentTypeCode')" prop="equipmentTypeCode" width="120" />
        <el-table-column :label="t('mes.equipment.status')" prop="status" width="100">
          <template #default="{ row }">
            <el-tag :type="getStatusType(row.status)">{{ getStatusText(row.status) }}</el-tag>
          </template>
        </el-table-column>
        <el-table-column :label="t('mes.equipment.todayOutput')" prop="todayOutput" width="100" />
        <el-table-column :label="t('mes.equipment.oee')" width="100">
          <template #default="{ row }">
            {{ row.utilizationRate?.toFixed(1) }}%
          </template>
        </el-table-column>
        <el-table-column :label="t('mes.equipment.ipAddress')" prop="ipAddress" width="140" />
        <el-table-column :label="t('mes.equipment.createdAt')" prop="createdAt" width="180" />
        <el-table-column :label="t('common.operation')" fixed="right" width="280">
          <template #default="{ row }">
            <el-button link type="primary" size="small" @click="handleView(row)">{{ t('common.view') }}</el-button>
            <el-button link type="primary" size="small" @click="handleEdit(row)">{{ t('common.edit') }}</el-button>
            <el-button link type="success" size="small" @click="handleStartTask(row)" v-if="row.status === 'IDLE'">{{ t('mes.equipment.startTask') }}</el-button>
            <el-button link type="warning" size="small" @click="handleReportBreakdown(row)" v-if="row.status === 'RUNNING'">{{ t('mes.equipment.reportBreakdown') }}</el-button>
            <el-button link type="info" size="small" @click="handleMaintenance(row)" v-if="row.status === 'IDLE'">{{ t('mes.equipment.startMaintenance') }}</el-button>
            <el-button link type="danger" size="small" @click="handleDelete(row)">{{ t('common.delete') }}</el-button>
          </template>
        </el-table-column>
      </el-table>

      <el-pagination
        v-model:current-page="queryParams.pageNum"
        v-model:page-size="queryParams.pageSize"
        :total="total"
        :page-sizes="[10, 20, 50, 100]"
        layout="total, sizes, prev, pager, next, jumper"
        @size-change="handleSizeChange"
      />
    </el-card>
  </div>
</template>

<script setup lang="ts">
import { ref, reactive, computed, onMounted, onBeforeUnmount } from 'vue'
import { useRouter } from 'vue-router'
import { useI18n } from 'vue-i18n'
import { ElMessage, ElMessageBox } from 'element-plus'
import type { Equipment, EquipmentStatus } from '@/apis/equipment'
import { 
  getEquipmentListAPI, 
  deleteEquipmentAPI,
  startTaskAPI,
  reportBreakdownAPI,
  startMaintenanceAPI 
} from '@/apis/equipment'

const { t } = useI18n()

const router = useRouter()

const loading = ref(false)
const allEquipment = ref<Equipment[]>([])
let listRequestId = 0
let disposed = false

const queryParams = reactive({
  equipmentCode: '',
  equipmentName: '',
  status: '' as EquipmentStatus | '',
  pageNum: 1,
  pageSize: 10
})

const filteredEquipment = computed(() => {
  const code = queryParams.equipmentCode.trim().toLocaleLowerCase()
  const name = queryParams.equipmentName.trim().toLocaleLowerCase()
  return allEquipment.value.filter(item =>
    (!code || item.equipmentCode.toLocaleLowerCase().includes(code)) &&
    (!name || item.equipmentName.toLocaleLowerCase().includes(name)) &&
    (!queryParams.status || item.status === queryParams.status)
  )
})

const equipmentList = computed(() => {
  const start = (queryParams.pageNum - 1) * queryParams.pageSize
  return filteredEquipment.value.slice(start, start + queryParams.pageSize)
})

const total = computed(() => filteredEquipment.value.length)

const getList = async () => {
  if (disposed) return
  const requestId = ++listRequestId
  loading.value = true
  try {
    const res = await getEquipmentListAPI()
    if (disposed || requestId !== listRequestId) return
    allEquipment.value = res.data
  } catch (error: unknown) {
    if (disposed || requestId !== listRequestId) return
    console.error('Failed to load equipment list:', error)
    ElMessage.error(t('mes.equipment.fetchListFailed'))
  } finally {
    if (!disposed && requestId === listRequestId) loading.value = false
  }
}

const getEquipmentId = (row: Equipment) => {
  const id = row.id
  if (typeof id === 'number' && Number.isSafeInteger(id) && id > 0) return id
  ElMessage.error(t('message.operationFailed'))
  return null
}

const handleQuery = () => {
  queryParams.pageNum = 1
  getList()
}

const resetQuery = () => {
  queryParams.equipmentCode = ''
  queryParams.equipmentName = ''
  queryParams.status = ''
  handleQuery()
}

const handleAdd = () => {
  router.push('/mes/equipment/form')
}

const handleEdit = (row: Equipment) => {
  const id = getEquipmentId(row)
  if (!id) return
  router.push({ path: '/mes/equipment/form', query: { id } })
}

const handleView = (row: Equipment) => {
  const id = getEquipmentId(row)
  if (!id) return
  router.push({ path: '/mes/equipment/detail', query: { id } })
}

const promptEquipmentTaskNumber = async () => {
  const result = await ElMessageBox.prompt(t('mes.equipment.taskNoPlaceholder'), t('mes.equipment.startTask'), {
    confirmButtonText: t('common.confirmText'),
    cancelButtonText: t('common.cancelText'),
    inputPattern: /.+/,
    inputErrorMessage: t('mes.equipment.taskNoError')
  })
  return result.value
}

const handleStartTask = async (row: Equipment) => {
  const id = getEquipmentId(row)
  if (!id) return
  try {
    const taskNo = await promptEquipmentTaskNumber()
    if (!taskNo) return
    await startTaskAPI(id, taskNo)
    ElMessage.success(t('mes.equipment.taskStartSuccess'))
    await getList()
  } catch (error: unknown) {
    if (error === 'cancel' || error === 'close') return
    console.error('Failed to start equipment task:', error)
    ElMessage.error(t('mes.equipment.taskStartFailed'))
  }
}

const handleReportBreakdown = async (row: Equipment) => {
  const id = getEquipmentId(row)
  if (!id) return
  try {
    await ElMessageBox.confirm(t('mes.equipment.confirmBreakdown'), t('common.warning'), {
      type: 'warning'
    })
    await reportBreakdownAPI(id)
    ElMessage.success(t('mes.equipment.breakdownReported'))
    await getList()
  } catch (error: unknown) {
    if (error !== 'cancel' && error !== 'close') {
      console.error('Failed to report equipment breakdown:', error)
      ElMessage.error(t('mes.equipment.breakdownReportFailed'))
    }
  }
}

const handleMaintenance = async (row: Equipment) => {
  const id = getEquipmentId(row)
  if (!id) return
  try {
    await ElMessageBox.confirm(t('mes.equipment.confirmMaintenance'), t('common.warning'), {
      type: 'warning'
    })
    await startMaintenanceAPI(id)
    ElMessage.success(t('mes.equipment.maintenanceStarted'))
    await getList()
  } catch (error: unknown) {
    if (error !== 'cancel' && error !== 'close') {
      console.error('Failed to start equipment maintenance:', error)
      ElMessage.error(t('mes.equipment.maintenanceStartFailed'))
    }
  }
}

const handleDelete = async (row: Equipment) => {
  const id = getEquipmentId(row)
  if (!id) return
  try {
    await ElMessageBox.confirm(t('mes.equipment.confirmDelete'), t('common.warning'), {
      type: 'warning'
    })
    await deleteEquipmentAPI(id)
    ElMessage.success(t('mes.equipment.deleteSuccess'))
    await getList()
  } catch (error: unknown) {
    if (error !== 'cancel' && error !== 'close') {
      console.error('Failed to delete equipment:', error)
      ElMessage.error(t('mes.equipment.deleteFailed'))
    }
  }
}

const getStatusType = (status?: string): 'success' | 'warning' | 'danger' | 'info' | undefined => {
  const map: Record<string, 'success' | 'warning' | 'danger' | 'info' | undefined> = {
    IDLE: 'info',
    RUNNING: 'success',
    BREAKDOWN: 'danger',
    MAINTENANCE: 'warning',
    OFFLINE: 'info',
    ONLINE: 'success',
    WARNING: 'warning',
    ERROR: 'danger'
  }
  return map[status || ''] || 'info'
}

const getStatusText = (status?: string) => {
  const map: Record<string, string> = {
    IDLE: t('mes.equipment.statusIdle'),
    RUNNING: t('mes.equipment.statusRunning'),
    BREAKDOWN: t('mes.equipment.statusBreakdown'),
    MAINTENANCE: t('mes.equipment.statusMaintenance'),
    OFFLINE: t('mes.equipment.statusOffline'),
    ONLINE: t('mes.equipment.statusOnline'),
    WARNING: t('mes.equipment.statusWarning'),
    ERROR: t('mes.equipment.statusError')
  }
  return map[status || ''] || status
}

const handleSizeChange = () => {
  queryParams.pageNum = 1
}

onMounted(() => {
  getList()
})

onBeforeUnmount(() => {
  disposed = true
  listRequestId += 1
})
</script>

<style scoped>
.equipment-container {
  padding: 20px;
}

.filter-card {
  margin-bottom: 20px;
}

.filter-form {
  display: flex;
  flex-wrap: wrap;
  gap: 10px;
}

.toolbar {
  margin-bottom: 15px;
}
</style>
import { ref, onMounted, reactive } from 'vue'
import { ElMessage, ElMessageBox } from 'element-plus'
import {
  getWarehouseListAPI,
  createWarehouseAPI,
  updateWarehouseAPI,
  deleteWarehouseAPI,
  getInboundOrderListAPI,
  getOutboundOrderListAPI,
  getInventoryListAPI
} from '@/apis/warehouse'
import type { WarehouseDTO, InboundOrderDTO, OutboundOrderDTO, InventoryDTO } from '@/apis/warehouse'
import { DEFAULT_PAGE_SIZE } from '@/constants'
import { t } from '@/locales'

export const useWarehouseManagement = () => {
const activeTab = ref('warehouse')


const warehouseQuery = ref<{ pageNum: number; pageSize: number; status?: string }>({ pageNum: 1, pageSize: DEFAULT_PAGE_SIZE, status: undefined })
const warehouseList = ref<WarehouseDTO[]>([])
const warehouseTotal = ref(0)
const warehouseLoading = ref(false)
const warehouseDialogVisible = ref(false)
const warehouseDialogTitle = ref('')
const warehouseForm = reactive<WarehouseDTO>({
  warehouseCode: '',
  warehouseName: '',
  address: '',
  province: '',
  city: '',
  district: '',
  contactName: '',
  contactPhone: '',
  managerName: '',
  capacity: 0,
  status: 'ACTIVE'
})
const warehouseFormRef = ref()


const inboundQuery = ref({ pageNum: 1, pageSize: DEFAULT_PAGE_SIZE, warehouseId: undefined as number | undefined, status: undefined as string | undefined })
const inboundList = ref<InboundOrderDTO[]>([])
const inboundTotal = ref(0)
const inboundLoading = ref(false)


const outboundQuery = ref({ pageNum: 1, pageSize: DEFAULT_PAGE_SIZE, warehouseId: undefined as number | undefined, status: undefined as string | undefined })
const outboundList = ref<OutboundOrderDTO[]>([])
const outboundTotal = ref(0)
const outboundLoading = ref(false)


const inventoryQuery = ref({ pageNum: 1, pageSize: DEFAULT_PAGE_SIZE, warehouseId: undefined as number | undefined, productName: '', skuCode: '' })
const inventoryList = ref<InventoryDTO[]>([])
const inventoryTotal = ref(0)
const inventoryLoading = ref(false)


const getWarehouseList = async () => {
  warehouseLoading.value = true
  try {
    const response = await getWarehouseListAPI(warehouseQuery.value)
    warehouseList.value = response.data.list
    warehouseTotal.value = response.data.total
  } catch {
    ElMessage.error(t('common.queryFailed'))
  } finally {
    warehouseLoading.value = false
  }
}

const handleWarehouseSearch = () => {
  warehouseQuery.value.pageNum = 1
  getWarehouseList()
}

const handleWarehouseReset = () => {
  warehouseQuery.value = { pageNum: 1, pageSize: DEFAULT_PAGE_SIZE }
  getWarehouseList()
}

const handleWarehouseAdd = () => {
  warehouseDialogTitle.value = t('warehouse.addWarehouse')
  Object.assign(warehouseForm, {
    id: undefined,
    warehouseCode: '',
    warehouseName: '',
    address: '',
    province: '',
    city: '',
    district: '',
    contactName: '',
    contactPhone: '',
    managerName: '',
    capacity: 0,
    status: 'ACTIVE'
  })
  warehouseDialogVisible.value = true
}

const handleWarehouseEdit = (row: WarehouseDTO) => {
  warehouseDialogTitle.value = t('warehouse.editWarehouse')
  Object.assign(warehouseForm, { ...row })
  warehouseDialogVisible.value = true
}

const handleWarehouseDelete = async (row: WarehouseDTO) => {
  try {
    await ElMessageBox.confirm(t('warehouse.confirmDelete'), t('common.warning'), {
      type: 'warning'
    })
    await deleteWarehouseAPI(row.id!)
    ElMessage.success(t('common.deleteSuccess'))
    getWarehouseList()
  } catch {
    
  }
}

const handleWarehouseSubmit = async () => {
  try {
    if (warehouseForm.id) {
      await updateWarehouseAPI(warehouseForm.id, warehouseForm)
      ElMessage.success(t('common.updateSuccess'))
    } else {
      await createWarehouseAPI(warehouseForm)
      ElMessage.success(t('common.createSuccess'))
    }
    warehouseDialogVisible.value = false
    getWarehouseList()
  } catch {
    ElMessage.error(t('common.operationFailed'))
  }
}

const handleWarehouseSizeChange = (val: number) => {
  warehouseQuery.value.pageSize = val
  getWarehouseList()
}

const handleWarehouseCurrentChange = (val: number) => {
  warehouseQuery.value.pageNum = val
  getWarehouseList()
}


const getInboundList = async () => {
  inboundLoading.value = true
  try {
    const response = await getInboundOrderListAPI(inboundQuery.value)
    inboundList.value = response.data.list
    inboundTotal.value = response.data.total
  } catch {
    ElMessage.error(t('common.queryFailed'))
  } finally {
    inboundLoading.value = false
  }
}

const handleInboundSearch = () => {
  inboundQuery.value.pageNum = 1
  getInboundList()
}

const handleInboundSizeChange = (val: number) => {
  inboundQuery.value.pageSize = val
  getInboundList()
}

const handleInboundCurrentChange = (val: number) => {
  inboundQuery.value.pageNum = val
  getInboundList()
}


const getOutboundList = async () => {
  outboundLoading.value = true
  try {
    const response = await getOutboundOrderListAPI(outboundQuery.value)
    outboundList.value = response.data.list
    outboundTotal.value = response.data.total
  } catch {
    ElMessage.error(t('common.queryFailed'))
  } finally {
    outboundLoading.value = false
  }
}

const handleOutboundSearch = () => {
  outboundQuery.value.pageNum = 1
  getOutboundList()
}

const handleOutboundSizeChange = (val: number) => {
  outboundQuery.value.pageSize = val
  getOutboundList()
}

const handleOutboundCurrentChange = (val: number) => {
  outboundQuery.value.pageNum = val
  getOutboundList()
}


const getInventoryList = async () => {
  inventoryLoading.value = true
  try {
    const response = await getInventoryListAPI(inventoryQuery.value)
    inventoryList.value = response.data.list
    inventoryTotal.value = response.data.total
  } catch {
    ElMessage.error(t('common.queryFailed'))
  } finally {
    inventoryLoading.value = false
  }
}

const handleInventorySearch = () => {
  inventoryQuery.value.pageNum = 1
  getInventoryList()
}

const handleInventoryReset = () => {
  inventoryQuery.value = { pageNum: 1, pageSize: DEFAULT_PAGE_SIZE, warehouseId: undefined, productName: '', skuCode: '' }
  getInventoryList()
}

const handleInventorySizeChange = (val: number) => {
  inventoryQuery.value.pageSize = val
  getInventoryList()
}

const handleInventoryCurrentChange = (val: number) => {
  inventoryQuery.value.pageNum = val
  getInventoryList()
}

const statusOptions = [
  { value: 'ACTIVE', label: t('warehouse.statusActive') },
  { value: 'INACTIVE', label: t('warehouse.statusInactive') },
  { value: 'MAINTENANCE', label: t('warehouse.statusMaintenance') }
]

const inboundStatusOptions = [
  { value: 'PENDING', label: t('warehouse.inboundPending') },
  { value: 'IN_TRANSIT', label: t('warehouse.inboundInTransit') },
  { value: 'RECEIVED', label: t('warehouse.inboundReceived') },
  { value: 'REJECTED', label: t('warehouse.inboundRejected') },
  { value: 'CANCELLED', label: t('warehouse.inboundCancelled') }
]

const outboundStatusOptions = [
  { value: 'PENDING', label: t('warehouse.outboundPending') },
  { value: 'PICKING', label: t('warehouse.outboundPicking') },
  { value: 'SHIPPED', label: t('warehouse.outboundShipped') },
  { value: 'DELIVERED', label: t('warehouse.outboundDelivered') },
  { value: 'CANCELLED', label: t('warehouse.outboundCancelled') }
]

onMounted(() => {
  getWarehouseList()
})

  return {
    activeTab,
    warehouseQuery,
    warehouseList,
    warehouseTotal,
    warehouseLoading,
    warehouseDialogVisible,
    warehouseDialogTitle,
    warehouseForm,
    warehouseFormRef,
    inboundQuery,
    inboundList,
    inboundTotal,
    inboundLoading,
    outboundQuery,
    outboundList,
    outboundTotal,
    outboundLoading,
    inventoryQuery,
    inventoryList,
    inventoryTotal,
    inventoryLoading,
    getWarehouseList,
    handleWarehouseSearch,
    handleWarehouseReset,
    handleWarehouseAdd,
    handleWarehouseEdit,
    handleWarehouseDelete,
    handleWarehouseSubmit,
    handleWarehouseSizeChange,
    handleWarehouseCurrentChange,
    getInboundList,
    handleInboundSearch,
    handleInboundSizeChange,
    handleInboundCurrentChange,
    getOutboundList,
    handleOutboundSearch,
    handleOutboundSizeChange,
    handleOutboundCurrentChange,
    getInventoryList,
    handleInventorySearch,
    handleInventoryReset,
    handleInventorySizeChange,
    handleInventoryCurrentChange,
    statusOptions,
    inboundStatusOptions,
    outboundStatusOptions
  }
}

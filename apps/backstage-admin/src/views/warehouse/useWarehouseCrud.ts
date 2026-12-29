import { reactive, ref, type Ref } from 'vue'
import { ElMessage, ElMessageBox } from 'element-plus'
import {
  getWarehouseListAPI,
  createWarehouseAPI,
  updateWarehouseAPI,
  deleteWarehouseAPI,
  type WarehouseDTO
} from '@/apis/warehouse'
import { DEFAULT_PAGE_SIZE } from '@/constants'
import { t } from '@/locales'

type Disposed = Ref<boolean>

function createWarehouseForm(): WarehouseDTO {
  return {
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
  }
}

function createWarehouseState() {
  return {
    warehouseQuery: ref<{ pageNum: number; pageSize: number; status?: string }>({ pageNum: 1, pageSize: DEFAULT_PAGE_SIZE, status: undefined }),
    warehouseList: ref<WarehouseDTO[]>([]),
    warehouseTotal: ref(0),
    warehouseLoading: ref(false),
    warehouseDialogVisible: ref(false),
    warehouseDialogTitle: ref(''),
    warehouseForm: reactive<WarehouseDTO>(createWarehouseForm()),
    warehouseFormRef: ref()
  }
}

type WarehouseState = ReturnType<typeof createWarehouseState>

async function loadWarehouseList(state: WarehouseState, requestId: number, currentRequestId: () => number, disposed: Disposed) {
  if (disposed.value) return
  state.warehouseLoading.value = true
  try {
    const response = await getWarehouseListAPI({ ...state.warehouseQuery.value })
    if (!disposed.value && requestId === currentRequestId()) {
      state.warehouseList.value = response.data.list
      state.warehouseTotal.value = response.data.total
    }
  } catch (error: unknown) {
    if (!disposed.value && requestId === currentRequestId()) {
      console.error('Failed to load warehouses:', error)
      ElMessage.error(t('message.operationFailed'))
    }
  } finally {
    if (!disposed.value && requestId === currentRequestId()) state.warehouseLoading.value = false
  }
}

function useWarehouseLoader(state: WarehouseState, disposed: Disposed) {
  let requestId = 0
  const getWarehouseList = () => loadWarehouseList(state, ++requestId, () => requestId, disposed)
  return { getWarehouseList }
}

type WarehouseLoader = ReturnType<typeof useWarehouseLoader>

function createWarehouseQueryActions(state: WarehouseState, loader: WarehouseLoader) {
  return {
    handleWarehouseSearch: () => {
      state.warehouseQuery.value.pageNum = 1
      return loader.getWarehouseList()
    },
    handleWarehouseReset: () => {
      state.warehouseQuery.value = { pageNum: 1, pageSize: DEFAULT_PAGE_SIZE }
      return loader.getWarehouseList()
    },
    handleWarehouseSizeChange: (value: number) => {
      state.warehouseQuery.value.pageSize = value
      return loader.getWarehouseList()
    },
    handleWarehouseCurrentChange: (value: number) => {
      state.warehouseQuery.value.pageNum = value
      return loader.getWarehouseList()
    }
  }
}

async function deleteWarehouseAction(row: WarehouseDTO, loader: WarehouseLoader, disposed: Disposed) {
  if (!row.id) return
  try {
    await ElMessageBox.confirm(t('warehouse.confirmDelete'), t('common.warning'), { type: 'warning' })
    await deleteWarehouseAPI(row.id)
    if (disposed.value) return
    ElMessage.success(t('common.deleteSuccess'))
    await loader.getWarehouseList()
  } catch (error: unknown) {
    if (disposed.value || error === 'cancel' || error === 'close') return
    console.error('Failed to delete warehouse:', error)
    ElMessage.error(t('message.operationFailed'))
  }
}

async function submitWarehouseAction(state: WarehouseState, loader: WarehouseLoader, disposed: Disposed) {
  try {
    if (state.warehouseForm.id) {
      await updateWarehouseAPI(state.warehouseForm.id, state.warehouseForm)
      ElMessage.success(t('common.updateSuccess'))
    } else {
      await createWarehouseAPI(state.warehouseForm)
      ElMessage.success(t('common.createSuccess'))
    }
    if (disposed.value) return
    state.warehouseDialogVisible.value = false
    await loader.getWarehouseList()
  } catch (error: unknown) {
    if (disposed.value) return
    console.error('Failed to save warehouse:', error)
    ElMessage.error(t('message.operationFailed'))
  }
}

function createWarehouseDialogActions(state: WarehouseState, loader: WarehouseLoader, disposed: Disposed) {
  const handleWarehouseAdd = () => {
    state.warehouseDialogTitle.value = t('warehouse.addWarehouse')
    Object.assign(state.warehouseForm, { id: undefined, ...createWarehouseForm() })
    state.warehouseDialogVisible.value = true
  }
  const handleWarehouseEdit = (row: WarehouseDTO) => {
    state.warehouseDialogTitle.value = t('warehouse.editWarehouse')
    Object.assign(state.warehouseForm, { ...row })
    state.warehouseDialogVisible.value = true
  }
  const handleWarehouseDelete = (row: WarehouseDTO) => deleteWarehouseAction(row, loader, disposed)
  const handleWarehouseSubmit = () => submitWarehouseAction(state, loader, disposed)
  return { handleWarehouseAdd, handleWarehouseEdit, handleWarehouseDelete, handleWarehouseSubmit }
}

export function useWarehouseCrud(disposed: Disposed) {
  const state = createWarehouseState()
  const loader = useWarehouseLoader(state, disposed)
  const queryActions = createWarehouseQueryActions(state, loader)
  const dialogActions = createWarehouseDialogActions(state, loader, disposed)
  const statusOptions = [
    { value: 'ACTIVE', label: t('warehouse.statusActive') },
    { value: 'INACTIVE', label: t('warehouse.statusInactive') },
    { value: 'MAINTENANCE', label: t('warehouse.statusMaintenance') }
  ]
  return { ...state, ...loader, ...queryActions, ...dialogActions, statusOptions }
}

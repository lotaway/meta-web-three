import { ref, type Ref } from 'vue'
import { ElMessage } from 'element-plus'
import { getInboundOrderListAPI, type InboundOrderDTO } from '@/apis/warehouse'
import { DEFAULT_PAGE_SIZE } from '@/constants'
import { t } from '@/locales'

type Disposed = Ref<boolean>

function createInboundState() {
  return {
    inboundQuery: ref({ pageNum: 1, pageSize: DEFAULT_PAGE_SIZE, warehouseId: undefined as number | undefined, status: undefined as string | undefined }),
    inboundList: ref<InboundOrderDTO[]>([]),
    inboundTotal: ref(0),
    inboundLoading: ref(false)
  }
}

type InboundState = ReturnType<typeof createInboundState>

async function loadInboundList(state: InboundState, requestId: number, currentRequestId: () => number, disposed: Disposed) {
  if (disposed.value) return
  state.inboundLoading.value = true
  try {
    const response = await getInboundOrderListAPI({ ...state.inboundQuery.value })
    if (!disposed.value && requestId === currentRequestId()) {
      state.inboundList.value = response.data.list
      state.inboundTotal.value = response.data.total
    }
  } catch (error: unknown) {
    if (!disposed.value && requestId === currentRequestId()) {
      console.error('Failed to load inbound orders:', error)
      ElMessage.error(t('message.operationFailed'))
    }
  } finally {
    if (!disposed.value && requestId === currentRequestId()) state.inboundLoading.value = false
  }
}

function useInboundLoader(state: InboundState, disposed: Disposed) {
  let requestId = 0
  const getInboundList = () => loadInboundList(state, ++requestId, () => requestId, disposed)
  return { getInboundList }
}

function createInboundQueryActions(state: InboundState, getInboundList: () => Promise<void>) {
  const handleInboundSearch = () => {
    state.inboundQuery.value.pageNum = 1
    return getInboundList()
  }
  const handleInboundSizeChange = (value: number) => {
    state.inboundQuery.value.pageSize = value
    return getInboundList()
  }
  const handleInboundCurrentChange = (value: number) => {
    state.inboundQuery.value.pageNum = value
    return getInboundList()
  }
  return { handleInboundSearch, handleInboundSizeChange, handleInboundCurrentChange }
}

export function useWarehouseInbound(disposed: Disposed) {
  const state = createInboundState()
  const loader = useInboundLoader(state, disposed)
  return { ...state, ...loader, ...createInboundQueryActions(state, loader.getInboundList) }
}

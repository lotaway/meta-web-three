import { ref, type Ref } from 'vue'
import { ElMessage } from 'element-plus'
import { getOutboundOrderListAPI, type OutboundOrderDTO } from '@/apis/warehouse'
import { DEFAULT_PAGE_SIZE } from '@/constants'
import { t } from '@/locales'

type Disposed = Ref<boolean>

function createOutboundState() {
  return {
    outboundQuery: ref({ pageNum: 1, pageSize: DEFAULT_PAGE_SIZE, warehouseId: undefined as number | undefined, status: undefined as string | undefined }),
    outboundList: ref<OutboundOrderDTO[]>([]),
    outboundTotal: ref(0),
    outboundLoading: ref(false)
  }
}

type OutboundState = ReturnType<typeof createOutboundState>

async function loadOutboundList(state: OutboundState, requestId: number, currentRequestId: () => number, disposed: Disposed) {
  if (disposed.value) return
  state.outboundLoading.value = true
  try {
    const response = await getOutboundOrderListAPI({ ...state.outboundQuery.value })
    if (!disposed.value && requestId === currentRequestId()) {
      state.outboundList.value = response.data.list
      state.outboundTotal.value = response.data.total
    }
  } catch (error: unknown) {
    if (!disposed.value && requestId === currentRequestId()) {
      console.error('Failed to load outbound orders:', error)
      ElMessage.error(t('message.operationFailed'))
    }
  } finally {
    if (!disposed.value && requestId === currentRequestId()) state.outboundLoading.value = false
  }
}

function useOutboundLoader(state: OutboundState, disposed: Disposed) {
  let requestId = 0
  const getOutboundList = () => loadOutboundList(state, ++requestId, () => requestId, disposed)
  return { getOutboundList }
}

function createOutboundQueryActions(state: OutboundState, getOutboundList: () => Promise<void>) {
  const handleOutboundSearch = () => {
    state.outboundQuery.value.pageNum = 1
    return getOutboundList()
  }
  const handleOutboundSizeChange = (value: number) => {
    state.outboundQuery.value.pageSize = value
    return getOutboundList()
  }
  const handleOutboundCurrentChange = (value: number) => {
    state.outboundQuery.value.pageNum = value
    return getOutboundList()
  }
  return { handleOutboundSearch, handleOutboundSizeChange, handleOutboundCurrentChange }
}

export function useWarehouseOutbound(disposed: Disposed) {
  const state = createOutboundState()
  const loader = useOutboundLoader(state, disposed)
  return { ...state, ...loader, ...createOutboundQueryActions(state, loader.getOutboundList) }
}

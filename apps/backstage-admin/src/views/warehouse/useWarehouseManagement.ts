import { onBeforeUnmount, onMounted, ref } from 'vue'
import { useWarehouseCrud } from './useWarehouseCrud'
import { useWarehouseInbound } from './useWarehouseInbound'
import { useWarehouseOutbound } from './useWarehouseOutbound'
import { useWarehouseInventory } from './useWarehouseInventory'

export const useWarehouseManagement = () => {
  const disposed = ref(false)
  const activeTab = ref('warehouse')
  const warehouse = useWarehouseCrud(disposed)
  const inbound = useWarehouseInbound(disposed)
  const outbound = useWarehouseOutbound(disposed)
  const inventory = useWarehouseInventory(disposed)
  onMounted(() => { void warehouse.getWarehouseList() })
  onBeforeUnmount(() => { disposed.value = true })
  return { activeTab, ...warehouse, ...inbound, ...outbound, ...inventory }
}

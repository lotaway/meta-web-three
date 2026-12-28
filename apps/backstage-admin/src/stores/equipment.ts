import { defineStore } from 'pinia'
import { ref } from 'vue'
import type { Equipment, EquipmentStatus } from '@/apis/equipment'
import {
  getEquipmentListAPI,
  getEquipmentByIdAPI,
  createEquipmentAPI,
  updateEquipmentAPI,
  deleteEquipmentAPI,
  startTaskAPI,
  completeTaskAPI,
  reportBreakdownAPI,
  repairEquipmentAPI,
  startMaintenanceAPI,
  completeMaintenanceAPI,
  bindWorkstationAPI,
  unbindWorkstationAPI,
  getEquipmentStatusAPI,
  type CreateEquipmentRequest,
  type UpdateEquipmentRequest
} from '@/apis/equipment'

export const useEquipmentStore = defineStore('equipment', () => {
  const equipmentList = ref<Equipment[]>([])
  const currentEquipment = ref<Equipment | null>(null)
  const loading = ref(false)
  const total = ref(0)
  let listRequestId = 0
  let detailRequestId = 0

  const queryParams = ref({
    workshopId: '',
    status: '' as EquipmentStatus | '',
    equipmentTypeCode: ''
  })

  const fetchEquipmentList = async (params?: {
    workshopId?: string
    status?: EquipmentStatus
    equipmentTypeCode?: string
  }) => {
    const requestId = ++listRequestId
    loading.value = true
    try {
      const res = await getEquipmentListAPI(params)
      if (requestId !== listRequestId) return
      const data = res.data
      equipmentList.value = data || []
      total.value = data?.length || 0
      return data || []
    } catch (error: unknown) {
      if (requestId === listRequestId) {
        console.error('Failed to fetch equipment list:', error)
        equipmentList.value = []
        total.value = 0
      }
      return []
    } finally {
      if (requestId === listRequestId) loading.value = false
    }
  }

  const fetchEquipmentById = async (id: number) => {
    const requestId = ++detailRequestId
    loading.value = true
    try {
      const res = await getEquipmentByIdAPI(id)
      if (requestId !== detailRequestId) return null
      const data = res.data
      currentEquipment.value = data
      return data
    } catch (error: unknown) {
      if (requestId === detailRequestId) {
        console.error('Failed to fetch equipment detail:', error)
        currentEquipment.value = null
      }
      return null
    } finally {
      if (requestId === detailRequestId) loading.value = false
    }
  }

  const createEquipment = async (data: CreateEquipmentRequest) => {
    loading.value = true
    try {
      return await createEquipmentAPI(data)
    } finally {
      loading.value = false
    }
  }

  const updateEquipment = async (id: number, data: UpdateEquipmentRequest) => {
    loading.value = true
    try {
      return await updateEquipmentAPI(id, data)
    } finally {
      loading.value = false
    }
  }

  const deleteEquipment = async (id: number) => {
    loading.value = true
    try {
      await deleteEquipmentAPI(id)
      return true
    } catch (error: unknown) {
      console.error('Failed to delete equipment:', error)
      return false
    } finally {
      loading.value = false
    }
  }

  const startTask = async (id: number, taskNo: string) => startTaskAPI(id, taskNo)

  const completeTask = async (id: number) => completeTaskAPI(id)

  const reportBreakdown = async (id: number, reason?: string) => reportBreakdownAPI(id, reason)

  const repair = async (id: number) => repairEquipmentAPI(id)

  const startMaintenance = async (id: number) => startMaintenanceAPI(id)

  const completeMaintenance = async (id: number) => completeMaintenanceAPI(id)

  const bindWorkstation = async (id: number, workstationId: string) => bindWorkstationAPI(id, workstationId)

  const unbindWorkstation = async (id: number) => unbindWorkstationAPI(id)

  const getStatus = async (id: number) => {
    try {
      return await getEquipmentStatusAPI(id)
    } catch (error: unknown) {
      console.error('Failed to fetch equipment status:', error)
      return null
    }
  }

  const reset = () => {
    listRequestId += 1
    detailRequestId += 1
    equipmentList.value = []
    currentEquipment.value = null
    loading.value = false
    total.value = 0
    queryParams.value = {
      workshopId: '',
      status: '',
      equipmentTypeCode: ''
    }
  }

  return {
    equipmentList,
    currentEquipment,
    loading,
    total,
    queryParams,
    fetchEquipmentList,
    fetchEquipmentById,
    createEquipment,
    updateEquipment,
    deleteEquipment,
    startTask,
    completeTask,
    reportBreakdown,
    repair,
    startMaintenance,
    completeMaintenance,
    bindWorkstation,
    unbindWorkstation,
    getStatus,
    reset
  }
})
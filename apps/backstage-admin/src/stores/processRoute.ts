import { defineStore } from 'pinia'
import { ref } from 'vue'
import { ElMessage } from 'element-plus'
import { t } from '@/locales'
import type { ProcessRoute } from '@/apis/processRoute'
import {
  getProcessRouteListAPI,
  getProcessRouteByIdAPI,
  getProcessRouteByCodeAPI,
  getProcessRouteByProductAPI,
  createProcessRouteAPI,
  updateProcessRouteAPI,
  deleteProcessRouteAPI,
  activateProcessRouteAPI,
  archiveProcessRouteAPI,
  validateProcessRouteAPI,
  getFirstStepAPI,
  getNextStepAPI,
  type CreateProcessRouteRequest,
  type UpdateProcessRouteRequest
} from '@/apis/processRoute'

export const useProcessRouteStore = defineStore('processRoute', () => {
  const routeList = ref<ProcessRoute[]>([])
  const currentRoute = ref<ProcessRoute | null>(null)
  const loading = ref(false)
  const total = ref(0)
  let listRequestId = 0
  let detailRequestId = 0

  const queryParams = ref({
    routeCode: '',
    routeName: '',
    status: '',
    pageNum: 1,
    pageSize: 10
  })

  const fetchRouteList = async (status?: string) => {
    const requestId = ++listRequestId
    loading.value = true
    try {
      const res = await getProcessRouteListAPI(status)
      if (requestId !== listRequestId) return
      const data = res.data
      routeList.value = data || []
      total.value = data?.length || 0
    } catch (error: unknown) {
      if (requestId === listRequestId) {
        console.error('Failed to fetch process route list:', error)
        ElMessage.error(t('common.queryFailed'))
        routeList.value = []
        total.value = 0
      }
    } finally {
      if (requestId === listRequestId) loading.value = false
    }
  }

  const fetchRouteById = async (id: number) => {
    const requestId = ++detailRequestId
    loading.value = true
    try {
      const res = await getProcessRouteByIdAPI(id)
      if (requestId !== detailRequestId) return null
      const data = res.data
      currentRoute.value = data
      return data
    } catch (error: unknown) {
      if (requestId === detailRequestId) {
        console.error('Failed to fetch process route detail:', error)
        ElMessage.error(t('common.queryFailed'))
        currentRoute.value = null
      }
      return null
    } finally {
      if (requestId === detailRequestId) loading.value = false
    }
  }

  const fetchRouteByCode = async (routeCode: string) => {
    try {
      return await getProcessRouteByCodeAPI(routeCode)
    } catch (error: unknown) {
      console.error('Failed to fetch process route by code:', error)
      ElMessage.error(t('common.queryFailed'))
      return null
    }
  }

  const fetchRouteByProduct = async (productCode: string) => {
    try {
      return await getProcessRouteByProductAPI(productCode)
    } catch (error: unknown) {
      console.error('Failed to fetch process route by product:', error)
      ElMessage.error(t('common.queryFailed'))
      return []
    }
  }

  const createRoute = async (data: CreateProcessRouteRequest) => {
    loading.value = true
    try {
      const result = await createProcessRouteAPI(data)
      return result
    } catch (error) {
      throw error
    } finally {
      loading.value = false
    }
  }

  const updateRoute = async (id: number, data: UpdateProcessRouteRequest) => {
    loading.value = true
    try {
      const result = await updateProcessRouteAPI(id, data)
      return result
    } catch (error) {
      throw error
    } finally {
      loading.value = false
    }
  }

  const deleteRoute = async (id: number) => {
    loading.value = true
    try {
      await deleteProcessRouteAPI(id)
      return true
    } catch (error: unknown) {
      console.error('Failed to delete process route:', error)
      ElMessage.error(t('common.operationFailed'))
      return false
    } finally {
      loading.value = false
    }
  }

  const activateRoute = async (id: number) => {
    try {
      const result = await activateProcessRouteAPI(id)
      return result
    } catch (error) {
      throw error
    }
  }

  const archiveRoute = async (id: number) => {
    try {
      const result = await archiveProcessRouteAPI(id)
      return result
    } catch (error) {
      throw error
    }
  }

  const validateRoute = async (id: number) => {
    try {
      const result = await validateProcessRouteAPI(id)
      return result
    } catch (error) {
      throw error
    }
  }

  const getFirstStep = async (id: number) => {
    try {
      return await getFirstStepAPI(id)
    } catch (error: unknown) {
      console.error('Failed to fetch first process step:', error)
      ElMessage.error(t('common.queryFailed'))
      return null
    }
  }

  const getNextStep = async (id: number, stepNo: number) => {
    try {
      return await getNextStepAPI(id, stepNo)
    } catch (error: unknown) {
      console.error('Failed to fetch next process step:', error)
      ElMessage.error(t('common.queryFailed'))
      return null
    }
  }

  const reset = () => {
    listRequestId += 1
    detailRequestId += 1
    routeList.value = []
    currentRoute.value = null
    loading.value = false
    total.value = 0
    queryParams.value = {
      routeCode: '',
      routeName: '',
      status: '',
      pageNum: 1,
      pageSize: 10
    }
  }

  return {
    routeList,
    currentRoute,
    loading,
    total,
    queryParams,
    fetchRouteList,
    fetchRouteById,
    fetchRouteByCode,
    fetchRouteByProduct,
    createRoute,
    updateRoute,
    deleteRoute,
    activateRoute,
    archiveRoute,
    validateRoute,
    getFirstStep,
    getNextStep,
    reset
  }
})
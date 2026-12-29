import type { Forecast, ForecastQueryParam } from '@/apis/forecasting'

type ForecastCreateParam = {
  skuCode: string
  skuName: string
  warehouseId: number
  forecastDate: string
  quantity: number
  modelName?: string
}

type ForecastModelCreateParam = {
  modelName: string
  modelType: string
  algorithm: string
  trainingDays: number
}

type ForecastForm = {
  skuCode: string
  skuName: string
  warehouseId: number
  forecastDate: string
  quantity: number
  modelName: string
}

type ModelForm = {
  modelName: string
  modelType: string
  algorithm: string
  trainingDays: number
}

export const getForecastWarehouseId = (value: unknown) => {
  const id = Number(value)
  return Number.isSafeInteger(id) && id > 0 ? id : null
}

export const filterForecasts = (items: Forecast[], query: ForecastQueryParam) => {
  const skuCode = query.skuCode?.trim().toLowerCase()
  const status = query.status
  return items.filter(item =>
    (!skuCode || item.skuCode.toLowerCase().includes(skuCode)) &&
    (!status || item.status === status)
  )
}

export const isForecastFormValid = (form: ForecastForm) =>
  Boolean(form.skuCode.trim() && form.forecastDate) &&
  Number.isSafeInteger(form.warehouseId) &&
  form.warehouseId > 0

export const buildForecastPayload = (form: ForecastForm): ForecastCreateParam => ({
  ...form,
  skuCode: form.skuCode.trim(),
  skuName: form.skuName.trim(),
  modelName: form.modelName.trim() || undefined
})

export const getInitialForecastForm = (): ForecastForm => ({
  skuCode: '',
  skuName: '',
  warehouseId: 1,
  forecastDate: '',
  quantity: 100,
  modelName: ''
})

export const isModelFormValid = (form: ModelForm) => Boolean(form.modelName.trim())

export const buildModelPayload = (form: ModelForm): ForecastModelCreateParam => ({
  ...form,
  modelName: form.modelName.trim()
})

export const getInitialModelForm = (): ModelForm => ({
  modelName: '',
  modelType: 'DEMAND_FORECAST',
  algorithm: 'ARIMA',
  trainingDays: 30
})

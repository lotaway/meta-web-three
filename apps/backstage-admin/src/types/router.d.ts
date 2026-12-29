import type { RouteRecordRaw } from 'vue-router'

export type RouteRecordExt = RouteRecordRaw & {
    hidden?: boolean
    sort?: number
    children?: RouteRecordExt[]
    alwaysShow?: boolean
}

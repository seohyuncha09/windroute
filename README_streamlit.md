# ERA5 바람장 항로 분석 앱

## 구성 파일

- `app.py`: Streamlit 웹 화면. 지도 클릭으로 출발지·도착지를 지정하고 결과를 시각화합니다.
- `asia_wind_route_interactive_hf.py`: 기존 최적 항로 계산 모듈 및 Hugging Face 파일 다운로드 기능.
- `requirements.txt`: 실행에 필요한 패키지 목록.

## 주요 변경 사항

1. 좌표 입력 대신 Folium 지도에서 출발지와 도착지를 클릭해 지정합니다.
2. `세 기압면 모두 계산하기`를 누르면 300, 250, 200 hPa를 한 번에 계산합니다.
3. 계산 후 결과 화면에서 기압면을 선택해 지도와 수치를 확인합니다.
4. 풍속 표시와 풍향 표시를 계산 결과 화면에서 각각 켜고 끌 수 있습니다.
5. NetCDF 파일은 앱을 처음 계산할 때 Hugging Face Hub에서 내려받고, 캐시를 재사용합니다.

## 실행

```bash
py -m pip install -r requirements.txt
py -m streamlit run app.py
```

## Streamlit Community Cloud 배포

GitHub 저장소 최상위에 위 세 파일을 올린 뒤 Streamlit Community Cloud에서 해당 저장소와 `app.py`를 지정합니다.

## 참고

OpenStreetMap 타일을 불러오려면 브라우저에서 인터넷 연결이 필요합니다. 이 앱은 ERA5의 한 시각 바람장을 비행 내내 고정하는 교육용 단순 모델이며 실제 항공 운항·항법에 사용하면 안 됩니다.

#include <bits/stdc++.h>
#include <iomanip>
#include <chrono>
#include <omp.h>
#include <mpi.h>

using namespace std::chrono;
using namespace std;

// #define int long long
#define endl "\n"
#define ss second
#define ff first

class Graph {
    int n, e;
    vector<vector<int>> A, RA;
    mt19937 gen = mt19937(42);
    
public:
    Graph(int n, int e) : n(n), e(e) {
        A.resize(n);
        RA.resize(n);

        int L = n / 4;
        int H = n / 3;
        generateCommunity(L, H);
    }
    
    class Community {
    private:
        int k;
        vector<int> Nodes;
        vector<int> Edges;
        Graph& G;
        uniform_int_distribution<> dis;

    public:
        Community(Graph& G, int k) : G(G), k(k), dis(0, k - 1) {
            Nodes.resize(k);
            Edges.resize(k);

            assignNodes();
            assignEdges();
        }
        
        void assignNodes(){
            int remain_n = G.n - k;
            vector<int> global(k, 1);
            
            omp_set_num_threads(4);
            #pragma omp parallel shared(dis)
            {
                int id = omp_get_thread_num();
                int num = omp_get_num_threads();

                mt19937 gen(42 + id);

                int s_i = (remain_n * id) / num;
                int e_i = min((remain_n * (id + 1)) / num, remain_n);

                vector<int> local(k, 0);
                for(int i = s_i; i < e_i; i++){
                    int idx = dis(gen);
                    local[idx]++;
                }

                #pragma omp critical
                {
                    for(int i = 0; i < k; i++)
                        global[i] += local[i];
                }
            }

            Nodes = global;
        }

        void assignEdges(){
            int global_mn_total = 0, global_mx_total = 0;
            vector<int> global_min_edges(k, 0), global_max_edges(k, 0);
            
            omp_set_num_threads(4);
            #pragma omp parallel for reduction(+:global_mn_total, global_mx_total)
            for(int i = 0; i < k; i++){
                int num = Nodes[i];
                int local_min_edge = num - 1;
                int local_max_edge = (num * (num - 1)) / 2;

                global_min_edges[i] += local_min_edge;
                global_max_edges[i] += local_max_edge;

                global_mn_total += local_min_edge;
                global_mx_total += local_max_edge;
            }

            vector<int> global = global_min_edges;
            int remain_e = min(G.e, global_mx_total) - global_mn_total;

            #pragma omp parallel shared(dis)
            {
                int id = omp_get_thread_num();
                int num = omp_get_num_threads();

                mt19937 gen(42 + id);

                int s_i = (remain_e * id) / num;
                int e_i = min((remain_e * (id + 1)) / num, remain_e);

                vector<int> local(k, 0);
                for(int i = s_i; i < e_i; i++){
                    int idx = dis(gen);
                    local[idx]++;
                }

                #pragma omp critical
                {
                    for(int i = 0; i < k; i++)
                        global[i] += local[i];
                }
            }

            for(int i = 0; i < k; i++)
                global[i] = min(global[i], global_max_edges[i]);
            
            Edges = global;
        }

        vector<vector<int>> getCommunities(int k){
            vector<int> v(G.n);
            iota(v.begin(), v.end(), 0);
            shuffle(v.begin(), v.end(), G.gen);

            int idx = 0;
            vector<vector<int>> communities(k);
            for(int i = 0; i < k; i++){
                for(int j = 0; j < Nodes[i]; j++){
                    communities[i].push_back(v[idx++]);
                }
            }

            return communities;
        }

        vector<pair<int, int>> getEdges() {
            vector<vector<int>> communities = getCommunities(k);
            vector<pair<int,int>> global_edges;
            
            omp_set_num_threads(4);
            #pragma omp parallel shared(Edges, communities)
            {
                int id = omp_get_thread_num();
                int num = omp_get_num_threads();

                for(int i = id; i < k; i += num){
                    vector<int> com = communities[i];
                    int sz = com.size();
                    
                    int e_c = Edges[i];
                    
                    int Try = 0;
                    set<pair<int,int>> local_edges;
                    uniform_int_distribution<> d(0, sz - 1);
                    
                    while((int)local_edges.size() < e_c && Try < 10 * e_c){
                        int u = com[d(G.gen)];
                        int v = com[d(G.gen)];
                        
                        if(u == v) continue;
                        if(u > v) swap(u, v);
                        
                        if(local_edges.find({u, v}) == local_edges.end())
                            local_edges.insert({v, u});
                        
                        Try++;
                    }

                    #pragma omp critical
                    {
                        for(auto i : local_edges)
                            global_edges.emplace_back(i);
                    }
                }
            }
            
            return global_edges;
        }
    };

    void generateCommunity(int L, int H){
        uniform_int_distribution<> dis(L, H);
        int k = dis(gen);

        Community C(*this, k);
        vector<pair<int, int>> c = C.getEdges();
        for(auto [u, v] : c){
            A[u].push_back(v);
            RA[v].push_back(u);
        }
    }

    vector<vector<int>> getAdjacencyList() const {
        return A;
    }

    vector<vector<int>> getReverseList() const { 
        return RA;
    }

    void printAdjacencyList(const vector<vector<int>> A) const {
        for(int i = 0; i < n; i++){
            cout << i << " -> ";
            for(auto k : A[i])
                cout << k << " ";
            cout << endl;
        }
    }
};

class CommunityFinder{
    vector<vector<int>> A;
    vector<vector<int>> communities;

public:
    CommunityFinder(const vector<vector<int>>& a) : A(a){
        computeCommunities();
    }

    void computeCommunities(){
        int n = A.size();
        vector<vector<int>> un_A(n);
        for(int u = 0; u < n; u++){
            for(int v : A[u]){
                un_A[u].push_back(v);
                un_A[v].push_back(u);
            }
        }

        vector<bool> vis(n, false);
        communities.clear();

        function<void(int, vector<int>&)> DFS = [&](int u, vector<int>& com){
            vis[u] = 1;
            com.push_back(u);

            for(int v : un_A[u]){
                if(!vis[v]) 
                    DFS(v, com);
            }
        };

        for(int i = 0; i < n; i++){
            if(!vis[i]){
                vector<int> com;
                DFS(i, com);
                communities.push_back(com);
            }
        }
    }

    vector<vector<int>> getCommunities() const {
        for(auto i : communities)
            sort(i.begin(), i.end());

        return communities;
    }

    void printCommunities() const {
        for(const auto& c : communities){
            for(int u : c) 
                cout << u << " ";
            cout << endl;
        }
    }
};

class InfluentialNodes{
    int n;
    vector<int> vis, order, component_num;
    vector<vector<int>> A, RA, components;
    
    void DFS1(int u){
        vis[u] = 1;
        for(int v : A[u]) 
            if(!vis[v]) 
                DFS1(v);

        order.push_back(u);
    }

    void DFS2(int u, int num){
        vis[u] = 1;
        component_num[u] = num;
        components[num].push_back(u);

        for(int v : RA[u]){
            if(!vis[v]) 
                DFS2(v, num);
        }
    }

public:
    InfluentialNodes(int n, const vector<vector<int>>& a, const vector<vector<int>>& ra) 
        : n(n), A(a), RA(ra) {}

    vector<int> getMinimalInfluentialNodes(const vector<int>& C){
        order.clear();
        components.clear();
        component_num.clear();

        vis.assign(n, 0);

        for(auto i : C){ 
            if(!vis[i]) 
                DFS1(i);
        }

        vis.assign(n, 0);
        component_num.assign(n, -1);
        reverse(order.begin(), order.end());

        for(int u : order){
            if(!vis[u]){
                components.emplace_back();
                DFS2(u, components.size() - 1);
            }
        }

        int scc = components.size();
        vector<vector<int>> DAG(scc);
        vector<int> in(scc, 0);

        for(int u = 0; u < n; u++){
            for(int v : A[u]){
                if(component_num[u] != component_num[v]){
                    DAG[component_num[u]].push_back(component_num[v]);
                    in[component_num[v]]++;
                }
            }
        }

        vector<int> res;
        for(int i = 0; i < scc; i++){
            if(in[i] == 0){
                res.push_back(*min_element(components[i].begin(), components[i].end()));
            }
        }

        return res;
    }
};

void printExecutionTime(double t1, double t2){
    double diff = t2 - t1;
    cout << "Time taken : " << fixed << setprecision(4) << (diff * 1000) << endl;
}

int main(int argc, char** argv){

    MPI_Init(&argc, &argv);
    
    int rank, size;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    if(rank == 0){
        double t1 = omp_get_wtime();
        
        int n = 15;
        int e = 15;
        
        Graph G(n, e);
        vector<vector<int>> A = G.getAdjacencyList();      
        vector<vector<int>> RA = G.getReverseList();    

        CommunityFinder CF(A);
        vector<vector<int>> C = CF.getCommunities();  
        vector<vector<int>> I;

        int worker_sz = size - 1;
        int community_sz = C.size();
        int chunk_sz = ((community_sz + worker_sz - 1) / worker_sz);

        MPI_Bcast(&n, 1, MPI_INT, 0, MPI_COMM_WORLD);

        for(int i = 0; i < n; i++){
            vector<int> v = A[i];
            int sz = v.size();
            MPI_Bcast(&sz, 1, MPI_INT, 0, MPI_COMM_WORLD);
            MPI_Bcast(v.data(), sz, MPI_INT, 0, MPI_COMM_WORLD); 
        }

        for(int i = 0; i < n; i++){
            vector<int> v = RA[i];
            int sz = v.size();
            MPI_Bcast(&sz, 1, MPI_INT, 0, MPI_COMM_WORLD);
            MPI_Bcast(v.data(), sz, MPI_INT, 0, MPI_COMM_WORLD); 
        }

        for(int i = 1; i < size; i++){
            int s_i = (i - 1) * chunk_sz;
            int e_i = min(s_i + chunk_sz, community_sz);

            int diff = e_i - s_i;
            MPI_Send(&diff, 1, MPI_INT, i, 0, MPI_COMM_WORLD);

            for(int k = s_i; k < e_i; k++){
                int sz = C[k].size();
                MPI_Send(&sz, 1, MPI_INT, i, 0, MPI_COMM_WORLD);
                MPI_Send(C[k].data(), sz, MPI_INT, i, 0, MPI_COMM_WORLD);
            }
        }

        I.resize(community_sz);
        for(int i = 1; i < size; i++){
            int s_i = (i - 1) * chunk_sz;
            int e_i = min(s_i + chunk_sz, community_sz);
            
            for(int k = s_i; k < e_i; k++){
                int sz;
                MPI_Recv(&sz, 1, MPI_INT, i, 0, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
                I[k].resize(sz);
                MPI_Recv(I[k].data(), sz, MPI_INT, i, 0, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
            }
        }

        G.printAdjacencyList(A);
        CF.printCommunities();

        for(auto &v : I){
            for(auto i : v)
                cout << i << " ";
            cout << endl;
        }

        printExecutionTime(t1, omp_get_wtime());
    }else{
        int n;
        MPI_Bcast(&n, 1, MPI_INT, 0, MPI_COMM_WORLD);
        vector<vector<int>> A(n), RA(n);

        for(int i = 0; i < n; i++){
            int sz;
            MPI_Bcast(&sz, 1, MPI_INT, 0, MPI_COMM_WORLD);
            vector<int> v(sz);
            MPI_Bcast(v.data(), sz, MPI_INT, 0, MPI_COMM_WORLD);
            A[i] = v;
        }

        int diff;
        MPI_Recv(&diff, 1, MPI_INT, 0, 0, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
        
        InfluentialNodes IN(n, A, RA);

        for(int i = 0; i < diff; i++){
            int sz;
            MPI_Recv(&sz, 1, MPI_INT, 0, 0, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
            vector<int> v(sz);
            MPI_Recv(v.data(), sz, MPI_INT, 0, 0, MPI_COMM_WORLD, MPI_STATUS_IGNORE);

            vector<int> res = IN.getMinimalInfluentialNodes(v);

            int res_sz = res.size();
            MPI_Send(&res_sz, 1, MPI_INT, 0, 0, MPI_COMM_WORLD);
            MPI_Send(res.data(), res_sz, MPI_INT, 0, 0, MPI_COMM_WORLD);
        }
    }
       
    MPI_Finalize();
    return 0;
} 